"""Minimal HTTP front end for the engine (stdlib only).

    python -m serve.server --preset 1b --ckpt exported.pt --port 8000

POST /generate   {"prompt": "text" | [token ids], "max_new_tokens": 64, "temperature": 0}
                 -> {"tokens": [...], "text": "...", "ttft_ms": .., "latency_ms": ..}
GET  /health     -> 200 when the engine loop is alive
GET  /metrics    -> queue depth, active slots, decode steps

Text is byte-level tokenized (ids 0-255) so the demo needs no tokenizer; a
real deployment puts the model's tokenizer here.

One process = one GPU = one engine. Scale out by running more replicas behind
a load balancer (see DESIGN.md); the engine loop is single-threaded by design
so all batching decisions happen in one place.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import Engine, Request, load_model

MAX_NEW_TOKENS_CAP = 1024
REQUEST_TIMEOUT_S = 120


def make_handler(engine: Engine, alive: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):
            if self.path == "/health":
                self._send(200 if alive.is_set() else 503, {"ok": alive.is_set()})
            elif self.path == "/metrics":
                self._send(200, {"queue_depth": engine.queue.qsize(),
                                 "active_slots": sum(r is not None for r in engine.slots),
                                 "max_slots": engine.max_slots, "decode_steps": engine.steps,
                                 "kv_cache_gib": round(engine.kv_gib, 2)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/generate":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                prompt = body["prompt"]
                toks = list(prompt.encode()) if isinstance(prompt, str) else [int(t) for t in prompt]
                if not toks:
                    raise ValueError("empty prompt")
                req = Request(toks, min(int(body.get("max_new_tokens", 64)), MAX_NEW_TOKENS_CAP),
                              float(body.get("temperature", 0.0)))
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"bad request: {e}"})
            engine.submit(req)
            if not req.done.wait(REQUEST_TIMEOUT_S):
                return self._send(504, {"error": "timeout"})
            if req.error:
                return self._send(400, {"error": req.error})
            text = bytes(t for t in req.output if t < 256).decode(errors="replace")
            self._send(200, {"tokens": req.output, "text": text,
                             "ttft_ms": (req.t_first - req.t_submit) * 1000,
                             "latency_ms": (req.t_done - req.t_submit) * 1000})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="1b")
    ap.add_argument("--ckpt", default=None, help="exported .pt; omit for random weights")
    ap.add_argument("--vocab-size", type=int, default=128_256)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-slots", type=int, default=32,
                    help="concurrent requests per GPU. Default 32: the latency (SLO) operating point "
                         "measured in DESIGN.md, which is far below what memory allows. "
                         "0 = as many as fit in free GPU memory (max throughput, worse latency). "
                         "Always checked against free GPU memory at startup.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    engine = Engine(load_model(args.ckpt, args.preset, args.vocab_size, args.max_len),
                    max_slots=args.max_slots, max_len=args.max_len)
    alive = threading.Event()

    def loop():
        alive.set()
        try:
            engine.run_forever()
        finally:
            alive.clear()

    threading.Thread(target=loop, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, alive))
    print(f"serving {args.preset} on http://{args.host}:{args.port} | slots {args.max_slots} | "
          f"KV cache {engine.kv_gib:.1f} GiB", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
