"""Capacity benchmark: how much traffic can one GPU serve?

Simulates `concurrency` users in a closed loop (each sends a new request as
soon as the last one finishes) directly against the engine, and reports
throughput and latency. These per-GPU numbers are the input to the capacity
plan in DESIGN.md.

    python -m serve.bench --preset 1b --concurrency 1 8 32 64 --prompt-len 512 --output-len 128
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .engine import Engine, Request, load_model


def run_level(engine: Engine, concurrency: int, prompt_len: int, output_len: int, duration: float,
              vocab: int) -> dict:
    stop = threading.Event()
    done: list[Request] = []
    lock = threading.Lock()
    rng = np.random.default_rng(concurrency)

    def user():
        while not stop.is_set():
            r = engine.submit(Request(rng.integers(0, vocab, prompt_len).tolist(), output_len))
            r.done.wait()
            with lock:
                done.append(r)

    eng_stop = threading.Event()
    loop = threading.Thread(target=engine.run_forever, args=(eng_stop,), daemon=True)
    loop.start()
    users = [threading.Thread(target=user, daemon=True) for _ in range(concurrency)]
    t0 = time.perf_counter()
    for u in users:
        u.start()
    time.sleep(duration)
    stop.set()
    for u in users:
        u.join()
    elapsed = time.perf_counter() - t0
    eng_stop.set()
    loop.join()

    lat = np.array([r.t_done - r.t_submit for r in done])
    ttft = np.array([r.t_first - r.t_submit for r in done])
    tpot = np.array([(r.t_done - r.t_first) / max(1, len(r.output) - 1) for r in done])
    out_tok = sum(len(r.output) for r in done)
    return {
        "concurrency": concurrency, "requests": len(done), "rps": len(done) / elapsed,
        "output_tok_per_s": out_tok / elapsed, "input_tok_per_s": len(done) * prompt_len / elapsed,
        "latency_p50_s": float(np.percentile(lat, 50)), "latency_p95_s": float(np.percentile(lat, 95)),
        "ttft_p50_ms": float(np.percentile(ttft, 50) * 1000), "ttft_p95_ms": float(np.percentile(ttft, 95) * 1000),
        "tpot_p50_ms": float(np.percentile(tpot, 50) * 1000),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="1b")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--vocab-size", type=int, default=128_256)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--out", default="results/serve_bench.jsonl")
    args = ap.parse_args()

    max_len = args.prompt_len + args.output_len
    model = load_model(args.ckpt, args.preset, args.vocab_size, max_len)
    engine = Engine(model, max_slots=max(args.concurrency), max_len=max_len)
    gpu = torch.cuda.get_device_name()
    # Warm up kernels before timing.
    run_level(engine, 2, args.prompt_len, 8, 3.0, args.vocab_size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"{gpu} | {args.preset} | prompt {args.prompt_len} | output {args.output_len}")
    print(f"{'users':>5} {'req/s':>7} {'out tok/s':>10} {'TTFT p50':>9} {'TTFT p95':>9} "
          f"{'TPOT p50':>9} {'lat p50':>8} {'lat p95':>8}")
    for c in args.concurrency:
        r = run_level(engine, c, args.prompt_len, args.output_len, args.duration, args.vocab_size)
        r.update(gpu=gpu, preset=args.preset, prompt_len=args.prompt_len, output_len=args.output_len)
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{c:5d} {r['rps']:7.2f} {r['output_tok_per_s']:10,.0f} {r['ttft_p50_ms']:7.0f}ms "
              f"{r['ttft_p95_ms']:7.0f}ms {r['tpot_p50_ms']:7.1f}ms {r['latency_p50_s']:7.2f}s "
              f"{r['latency_p95_s']:7.2f}s", flush=True)


if __name__ == "__main__":
    main()
