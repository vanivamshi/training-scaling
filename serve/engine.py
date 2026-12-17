"""A small continuous-batching inference engine.

The engine keeps a fixed pool of KV-cache slots. Each step it
  1. admits waiting requests into free slots (prefill, one request at a time),
  2. runs ONE decode step for every active slot together (a batched matmul),
  3. finishes slots that hit their token limit or EOS and frees them.
New requests therefore join between decode steps instead of waiting for the
whole batch to finish (static batching), which is what keeps GPU utilisation
and throughput high under real traffic with uneven output lengths.

Production engines (vLLM, SGLang, TensorRT-LLM) add paged KV memory, chunked
prefill, prefix caching and CUDA graphs on top of this same loop.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from queue import Empty, Queue

import torch
import torch.nn.functional as F

from scale.model import Transformer


@dataclass
class Request:
    prompt: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    eos_id: int | None = None
    # filled by the engine
    output: list[int] = field(default_factory=list)
    t_submit: float = field(default_factory=time.perf_counter)
    t_first: float | None = None
    t_done: float | None = None
    done: threading.Event = field(default_factory=threading.Event)
    error: str | None = None


def kv_bytes_per_slot(cfg, max_len: int, dtype=torch.bfloat16) -> int:
    """K and V for every layer, for one request of up to max_len tokens."""
    elem = torch.empty((), dtype=dtype).element_size()
    return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * max_len * elem


def workspace_bytes(cfg, max_slots: int, max_len: int, dtype=torch.bfloat16) -> int:
    """Rough peak of temporary tensors outside the KV cache: one prefill of
    max_len tokens (hidden, q/k/v, SwiGLU intermediates) and one decode step's
    fp32 logits + softmax for every slot."""
    elem = torch.empty((), dtype=dtype).element_size()
    prefill = max_len * (6 * cfg.dim + 3 * cfg.ffn_dim) * elem
    decode_logits = max_slots * cfg.vocab_size * 4 * 3
    return prefill + decode_logits


def plan_kv_slots(cfg, max_len: int, requested: int, free_bytes: int, total_bytes: int,
                  dtype=torch.bfloat16, cap: int = 256) -> int:
    """Check the KV cache fits in free GPU memory; requested=0 picks the most that fits.

    Keeps a safety reserve (10% of the GPU, at least 1 GiB) for the CUDA
    context, allocator fragmentation and kernels' own scratch space.
    """
    per_slot = kv_bytes_per_slot(cfg, max_len, dtype)
    reserve = max(1 << 30, total_bytes // 10)

    def need(n):
        return n * per_slot + workspace_bytes(cfg, n, max_len, dtype) + reserve

    fits = 0
    while fits < cap and need(fits + 1) <= free_bytes:
        fits += 1
    if requested == 0:
        if fits == 0:
            raise MemoryError(f"not even one KV slot of {max_len} tokens fits: "
                              f"{per_slot/2**30:.2f} GiB per slot, {free_bytes/2**30:.1f} GiB free")
        return fits
    if need(requested) > free_bytes:
        raise MemoryError(
            f"{requested} slots x {max_len} tokens need {need(requested)/2**30:.1f} GiB "
            f"(KV {requested*per_slot/2**30:.1f} + workspace + reserve) but only {free_bytes/2**30:.1f} GiB "
            f"is free after loading weights; at most {fits} slots fit. Lower max_slots or max_len, "
            f"or pass max_slots=0 to size automatically.")
    return requested


class Engine:
    def __init__(self, model: Transformer, max_slots: int = 64, max_len: int = 2048,
                 device: str = "cuda", dtype=torch.bfloat16):
        """max_slots=0 sizes the KV cache to the free GPU memory."""
        self.m = model.to(device=device, dtype=dtype).eval()
        cfg = model.cfg
        self.cfg = cfg
        if str(device).startswith("cuda"):
            free, total = torch.cuda.mem_get_info(torch.device(device))
            max_slots = plan_kv_slots(cfg, max_len, max_slots, free, total, dtype)
        elif max_slots == 0:
            raise ValueError("max_slots=0 (auto) needs a CUDA device")
        self.max_slots, self.max_len = max_slots, max_len
        shape = (max_slots, cfg.n_kv_heads, max_len, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.lens = torch.zeros(max_slots, dtype=torch.long, device=device)
        self.slots: list[Request | None] = [None] * max_slots
        self.last_tok = torch.zeros(max_slots, dtype=torch.long, device=device)
        self.queue: Queue[Request] = Queue()
        self.device = device
        self.steps = 0
        self.kv_gib = max_slots * kv_bytes_per_slot(cfg, max_len, dtype) / 2**30

    # ---- public -------------------------------------------------------------
    def submit(self, req: Request) -> Request:
        if len(req.prompt) + req.max_new_tokens > self.max_len:
            req.error = f"prompt + max_new_tokens exceeds max_len {self.max_len}"
            req.done.set()
        else:
            self.queue.put(req)
        return req

    def run_forever(self, stop: threading.Event | None = None) -> None:
        while stop is None or not stop.is_set():
            if not self.step():
                try:  # idle: block until a request arrives
                    req = self.queue.get(timeout=0.05)
                    self.queue.put(req)
                except Empty:
                    pass

    @torch.inference_mode()
    def step(self) -> bool:
        """One scheduler iteration. Returns False if there was nothing to do."""
        admitted = self._admit()
        active = [i for i, r in enumerate(self.slots) if r is not None]
        if not active:
            return admitted
        # Decode the contiguous slot range [0, hi): slicing the KV cache is a
        # view (no copy). Free slots inside the range are computed and ignored;
        # admission fills the lowest free slot, so the range stays compact.
        hi = active[-1] + 1
        is_active = torch.zeros(hi, dtype=torch.bool, device=self.device)
        is_active[active] = True
        logits = self._decode(hi, is_active)[active]
        nxt = self._sample(logits, [self.slots[i] for i in active])
        self._emit(active, nxt)
        self.steps += 1
        return True

    # ---- internals ------------------------------------------------------------
    def _admit(self) -> bool:
        admitted = False
        for i in range(self.max_slots):
            if self.slots[i] is not None:
                continue
            try:
                req = self.queue.get_nowait()
            except Empty:
                break
            logits = self._prefill(i, req.prompt)
            tok = self._sample(logits[None], [req])
            self.slots[i] = req
            self._emit([i], tok)
            admitted = True
        return admitted

    def _layer_qkv(self, layer, x, pos):
        b, s, _ = x.shape
        hd = self.cfg.head_dim
        h = layer.attention_norm(x)
        q = layer.attention.wq(h).view(b, s, -1, hd)
        k = layer.attention.wk(h).view(b, s, -1, hd)
        v = layer.attention.wv(h).view(b, s, -1, hd)
        cos, sin = self.m.rope_cos[pos], self.m.rope_sin[pos]  # (b, s, d/2)
        q, k = _rope_rows(q, cos, sin), _rope_rows(k, cos, sin)
        return q, k, v

    def _finish_layer(self, layer, x, attn):
        b, s = x.shape[:2]
        x = x + layer.attention.wo(attn.transpose(1, 2).reshape(b, s, -1))
        return x + layer.feed_forward(layer.ffn_norm(x))

    def _prefill(self, slot: int, prompt: list[int]) -> torch.Tensor:
        t = torch.tensor([prompt], device=self.device)
        s = t.shape[1]
        pos = torch.arange(s, device=self.device)[None]
        x = self.m.tok_embeddings(t)
        for li, layer in enumerate(self.m.layers.values()):
            q, k, v = self._layer_qkv(layer, x, pos)
            self.k[li][slot, :, :s] = k[0].transpose(0, 1)
            self.v[li][slot, :, :s] = v[0].transpose(0, 1)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            x = self._finish_layer(layer, x, attn)
        self.lens[slot] = s
        return self.m.output(self.m.norm(x[:, -1]))[0]

    def _decode(self, hi: int, is_active: torch.Tensor) -> torch.Tensor:
        pos = self.lens[:hi][:, None]                       # (b, 1): position of the new token
        x = self.m.tok_embeddings(self.last_tok[:hi][:, None])
        L = int(pos.max()) + 1                              # attend over the longest active cache
        mask = torch.arange(L, device=self.device)[None, :] <= pos  # (b, L): own history + new token
        mask = mask[:, None, None, :]                       # (b, 1, 1, L)
        rows = torch.arange(hi, device=self.device)
        for li, layer in enumerate(self.m.layers.values()):
            q, k, v = self._layer_qkv(layer, x, pos)
            self.k[li][rows, :, pos[:, 0]] = k[:, 0]
            self.v[li][rows, :, pos[:, 0]] = v[:, 0]
            kc, vc = self.k[li][:hi, :, :L], self.v[li][:hi, :, :L]   # views, no copy
            # GQA without copying K/V: a decode step has one query token, so the
            # `rep` query heads sharing a KV head can be laid out as a length-rep
            # "sequence" against that KV head. Exact, and keeps SDPA on a fused
            # kernel (enable_gqa + a mask falls back to repeat_interleave + bmm).
            b, kvh = q.shape[0], kc.shape[1]
            qg = q[:, 0].reshape(b, kvh, -1, q.shape[-1])            # (b, kvh, rep, d)
            attn = F.scaled_dot_product_attention(qg, kc, vc, attn_mask=mask)
            attn = attn.reshape(b, -1, 1, q.shape[-1])                # (b, H, 1, d)
            x = self._finish_layer(layer, x, attn)
        self.lens[:hi] += is_active.long()
        return self.m.output(self.m.norm(x[:, 0]))

    def _sample(self, logits: torch.Tensor, reqs: list[Request]) -> list[int]:
        temps = torch.tensor([r.temperature for r in reqs], device=logits.device)
        greedy = logits.argmax(-1)
        if (temps > 0).any():
            probs = F.softmax(logits.float() / temps.clamp(min=1e-5)[:, None], -1)
            sampled = torch.multinomial(probs, 1)[:, 0]
            greedy = torch.where(temps > 0, sampled, greedy)
        return greedy.tolist()

    def _emit(self, slots: list[int], toks: list[int]) -> None:
        now = time.perf_counter()
        for i, t in zip(slots, toks):
            r = self.slots[i]
            if r.t_first is None:
                r.t_first = now
            r.output.append(t)
            self.last_tok[i] = t
            if len(r.output) >= r.max_new_tokens or (r.eos_id is not None and t == r.eos_id):
                r.t_done = now
                r.done.set()
                self.slots[i] = None


def _rope_rows(x, cos, sin):
    # x: (b, s, h, d); cos/sin: (b, s, d/2) -- per-row positions
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).type_as(x)


def load_model(path: str | None, preset: str, vocab_size: int, max_len: int) -> Transformer:
    """Load an exported checkpoint (scripts/export_checkpoint.py), or random weights for benchmarking."""
    from scale.model import config_from_preset

    cfg = config_from_preset(preset, vocab_size=vocab_size, max_seq_len=max_len)
    m = Transformer(cfg)
    if path:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(sd)
    else:
        m.init_weights(0)
    return m
