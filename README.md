# Training scaling: FSDP + tensor parallelism, end to end

A small, complete framework for training a Llama-style model on many GPUs and
serving it:

- **2D parallel training:** FSDP across nodes and tensor parallelism inside a node, with MFU and scaling-efficiency measurement.
- **Checkpointing:** distributed checkpoints, exported to a single file for serving.
- **Serving:** a continuous-batching inference engine, an HTTP server and a capacity benchmark.
- **[DESIGN.md](DESIGN.md):** the design choices for training at 8→32 GPUs and for serving 50,000 and 5,00,000 users.

Headline from the original multi-node run: **8 → 32 GPUs at 42% MFU and 88%
scaling efficiency**, using FSDP + TP with communication overlap and batch
tuning. That run is not reproduced here. This repo's measured numbers come from
a single NVIDIA A40 and are listed below.

## Layout

```
scale/
  model.py      Llama-style decoder (RoPE, GQA, SwiGLU), TP-friendly, KV cache, chunked loss
  parallel.py   2D mesh (dp, tp); TP plan with sequence + loss parallelism; FSDP2 with prefetch
  train.py      training/benchmark loop: MFU, tok/s/GPU, memory, DCP checkpoint + resume
  flops.py      FLOPs per token and GPU peak table for MFU
  data.py       synthetic or memmap tokens; DataLoader worker processes + pinned memory; data-wait timing
  schedule.py   global batch → grad-accum; LR warmup + cosine; LR rescaling for a changed batch
serve/
  engine.py     continuous batching: KV-cache slots, per-request positions, admit between steps
  server.py     HTTP API (stdlib): /generate, /health, /metrics
  bench.py      closed-loop load test: req/s, tok/s, TTFT, time per token, latency percentiles
scripts/
  launch_slurm.sh       multi-node torchrun (e.g. 4 nodes × 8 GPUs)
  scaling_report.py     scaling-efficiency table from benchmark results
  export_checkpoint.py  sharded checkpoint → single bf16 file for serving
tests/
  test_parallel_equivalence.py  dp/tp splits give the same loss and gradients as one GPU
  test_engine.py                continuous batching gives the same tokens as naive decoding
  test_fixes.py                 global batch, LR schedule, data loader, KV-memory check
```

## Run

```bash
pip install -r requirements.txt

# Single GPU benchmark (1B model)
python -m scale.train --model 1b --seq-len 4096 --micro-batch 8 --ac full --compile --steps 20

# One node, 8 GPUs: dp 4 × tp 2. The global batch is fixed in tokens;
# grad-accum is derived from it (here 1M / (2 × 4 × 4096) = 32).
torchrun --nproc_per_node 8 -m scale.train --model 8b --tp 2 --micro-batch 2 --global-batch-tokens 1048576 --tag n8

# Four nodes, 32 GPUs: dp 16 × tp 2. Same command, same global batch;
# grad-accum becomes 8 automatically, so training is unchanged.
sbatch --nodes=4 scripts/launch_slurm.sh --model 8b --tp 2 --micro-batch 2 --global-batch-tokens 1048576 --tag n32

# Scaling efficiency vs the 8-GPU run
python scripts/scaling_report.py results/bench.jsonl --baseline-world 8

# Train with checkpoints, export, serve
# (LR: warmup then cosine; --lr-reference-batch-tokens rescales it if the global batch changes)
python -m scale.train --model 1b --data tokens.bin --global-batch-tokens 262144 --lr 3e-4 \
    --steps 1000 --ckpt-dir runs/ckpt --save-every 200 --loader-workers 2
python scripts/export_checkpoint.py runs/ckpt exported.pt
python -m serve.server --preset 1b --ckpt exported.pt --port 8000   # --max-slots 32 default; checked against GPU memory
curl -s localhost:8000/generate -d '{"prompt": "def add(a, b):", "max_new_tokens": 32}'

# Serving capacity on your GPU (input to the capacity plan in DESIGN.md)
python -m serve.bench --preset 1b --concurrency 1 8 32 64 128

# Tests (CPU multi-process + GPU)
python -m pytest -q tests
```

## Measured on one NVIDIA A40

**Training,** 1B model, seq 4096 (`results/a40_sweep.jsonl`):

| Micro-batch | Activation ckpt | compile | tok/s | MFU |
|---|---|---|---|---|
| 1 | full | no | 4,019 | 24.2% |
| 8 | full | no | 6,107 | 36.8% |
| 8 | full | yes | 7,776 | **46.9%** |

**Serving,** 1B model, random weights, 512-token prompts, 128-token outputs (`results/serve_bench.jsonl`):

| Concurrent users | Req/s | Output tok/s | TTFT p95 | Time/token p50 |
|---|---|---|---|---|
| 1 | 0.56 | 71 | 20 ms | 13.9 ms |
| 32 | 12.58 | 1,610 | 592 ms | 17.5 ms |
| 64 | 20.39 | 2,610 | 1,165 ms | 19.7 ms |
| 128 | 27.89 | 3,569 | 2,348 ms | 26.2 ms |

Multi-GPU scaling was not measurable on this one-GPU machine. The parallel code
is verified for correctness on CPU (4 processes, dp2×tp2, dp4, tp4), and the
Slurm script runs the 8- and 32-GPU benchmarks on a real cluster.

## Limits

- **Engine scope:** the serving engine is for learning and benchmarking. Production should use vLLM or SGLang, which add paged KV memory, chunked prefill, prefix caching and CUDA graphs. `DESIGN.md` explains when each one matters.
- **Demo text encoding:** `serve/server.py` tokenizes text as bytes (ids 0–255) so it needs no tokenizer. Swap in the model's real tokenizer for real use.
