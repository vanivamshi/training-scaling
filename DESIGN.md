# Design: training at scale, then serving to 50,000 and 5,00,000 users

This document explains the choices behind the code in this repo, in the order
a model goes through them: train it fast on many GPUs, turn the checkpoint
into a served model, then grow the serving system from 50k to 5 lakh users.

Numbers marked **measured** come from this repo on one NVIDIA A40.
Numbers marked **assumed** are inputs you should replace with your own.
The 8→32 GPU results (42% MFU, 88% scaling efficiency) come from the
original multi-node run, not from this machine.

**What is built versus designed:**

| Part | Status |
|---|---|
| Part 1–2: training framework, serving engine | **Built.** Run and tested on one A40; parallel correctness tested on CPU (4 processes). Multi-node execution is **not validated here**. |
| Part 3: 50,000 users | **Designed.** A capacity plan and architecture, not an implemented or load-tested system. |
| Part 4: 5,00,000 users | **Designed.** Same. |

---

## Part 1. Training: 8 → 32 GPUs

### 1.1 The two numbers that matter

| Metric | Definition | Why it matters |
|---|---|---|
| **MFU** (model FLOPs utilisation) | useful model FLOPs per second ÷ GPU peak FLOPs. Model FLOPs per token = 6·N + 12·layers·dim·seq (recomputation not counted) | How well each GPU is used. 40–50% is good for dense transformers; below 30% means something is stalling the GPU |
| **Scaling efficiency** | tokens/s per GPU at 32 GPUs ÷ tokens/s per GPU at 8 GPUs | How much of each added GPU you actually get. 88% means 32 GPUs give 3.5× the throughput of 8, not 4× |

`scale/flops.py` computes MFU. `scripts/scaling_report.py` computes scaling efficiency from benchmark runs.

### 1.2 Choice: FSDP across nodes + tensor parallelism inside a node

The model and optimiser state have to be split across GPUs. There are three ways to do it, each with a different communication pattern:

| Method | What is split | Communication | Where it should run |
|---|---|---|---|
| **FSDP** (fully sharded data parallel) | Weights, gradients and optimiser state, across data-parallel ranks | all-gather weights before each block, reduce-scatter gradients after; **once per block, overlappable with compute** | Across nodes (tolerates slower network) |
| **Tensor parallel (TP)** | Each weight matrix (column/row split) | all-reduce or reduce-scatter **inside every layer, on the critical path** | Inside a node only (NVLink, 300–900 GB/s) |
| Pipeline parallel | Layers into stages | point-to-point activations; adds pipeline "bubbles" | Very deep/large models; not needed here |

**Decision:** a 2D mesh `(dp, tp)` with TP as the inner dimension (`scale/parallel.py`).

- **TP stays inside one node (TP ≤ 8).** Its communication sits on the critical path of every layer, so it needs NVLink. TP across the inter-node network collapses MFU.
- **FSDP spans nodes.** It talks once per block, and that traffic overlaps with compute, so InfiniBand or RoCE bandwidth is enough.
- **Why add TP at all?** At 32 GPUs with pure FSDP, every GPU must hold at least one sequence, so the global batch is ≥ 32 × seq_len tokens. TP=2 halves the number of data-parallel ranks. That keeps the global batch at a size that still trains well, and it reduces FSDP all-gather volume per GPU. TP also cuts activation memory per GPU.
- **Mesh order (dp outer, tp inner)** makes ranks `0–1`, `2–3`, … form the TP groups. Consecutive ranks are on the same node.

| GPUs | Layout | Global batch at micro-batch 2, seq 4096 |
|---|---|---|
| 8 (1 node) | dp 4 × tp 2 | 32k tokens per micro-step; use grad-accum to reach the target batch |
| 32 (4 nodes) | dp 16 × tp 2 | 131k tokens per micro-step |

### 1.3 Choices inside the TP plan

| Choice | What it does | Why |
|---|---|---|
| **Sequence parallelism** | Norms and residual activations are split along the sequence between TP ranks; the all-reduce becomes reduce-scatter + all-gather | Same communication volume, but activation memory for norms/residuals drops by TP× |
| **Loss parallelism** | Cross-entropy is computed on vocab-sharded logits | Never gathers the full (tokens × 128k vocab) logits, which would be ~8 GB in fp32 |
| **Chunked loss when TP = 1** | Output projection + loss run in 4k-token chunks with recomputation | Same reason, without TP. **Measured:** without it, micro-batch 4 on the 1B model ran out of memory on the A40 |
| **Colwise q/k/v/w1/w3, rowwise wo/w2** | Standard Megatron split | One collective per attention block and one per MLP |

**Correctness check (measured):** `tests/test_parallel_equivalence.py` runs dp2×tp2, dp4, and tp4 against a single unsharded model. All runs give the same loss and gradient norm, so the parallel plan changes speed, not math.

**What that check does *not* cover.** The test runs on CPU processes over gloo. On one machine with one GPU, none of the following has been validated:

- NCCL collectives on real GPUs, and NVLink for the TP groups.
- Inter-node communication over InfiniBand/RoCE, and whether its bandwidth is enough to hide FSDP traffic.
- `scripts/launch_slurm.sh` on a real 4-node allocation.
- Distributed checkpoint save and restore across nodes, including restarting after a node failure.

Run the 8- and 32-GPU benchmarks (README) and one kill-and-resume test on the cluster before relying on any multi-node number.

### 1.4 Overlap: hiding communication behind compute

Scaling efficiency below 100% is communication that compute did not hide. The levers, in the order to try them:

1. **FSDP prefetch.** The all-gather for block *i+1* runs while block *i* computes. FSDP2 prefetches one block by default; `--prefetch-depth 2` goes deeper when the inter-node network is slow, at some memory cost.
2. **Keep the last block unsharded after forward.** Backward needs it immediately, so one all-gather per step disappears. This is the default in `apply_fsdp`.
3. **`--no-reshard-after-forward` (ZeRO-2 style).** Keeps all weights gathered between forward and backward. That removes the backward all-gathers in exchange for more memory. Use it when memory allows.
4. **`CUDA_DEVICE_MAX_CONNECTIONS`.** Lets communication kernels and compute kernels run concurrently. It is set in `launch_slurm.sh`.
5. **Gradient sync only on the last micro-step.** With gradient accumulation, `set_requires_gradient_sync(False)` skips the reduce-scatter on every micro-step except the last.
6. **NCCL on InfiniBand/RoCE.** Make sure NCCL is not falling back to TCP sockets; check `NCCL_DEBUG=INFO` once.

### 1.5 Batch tuning

**Rule:** fix the *global* batch (in tokens) for convergence, then choose micro-batch and grad-accum for speed.

**Enforced in code** (`scale/schedule.py`, `--global-batch-tokens`):

- **Derived grad-accum.** grad-accum is computed as global ÷ (micro-batch × dp × seq_len), with a clear error if the numbers don't divide. Going from 8 to 32 GPUs, or changing micro-batch, changes how the batch is computed, never what the model trains on.
- **Measured:** micro-batch 8 and micro-batch 2 at the same 65,536-token global batch give the same gradient norm at every step (0.30, 0.14, 0.10, 0.08, 0.08), losses equal to 3–4 decimals, and a 4× difference in speed.
- **LR schedule:** linear warmup, then cosine decay to a minimum.
- **LR rescaling.** If the global batch changes on purpose, `--lr-reference-batch-tokens` rescales the peak LR (square-root rule by default).
- **Resume check.** Checkpoints record the global batch and peak LR. A resume with a different batch prints a warning, and states whether the LR was rescaled or left unchanged.

- **Bigger micro-batch → bigger matmuls → higher MFU,** until memory runs out.
- **Activation checkpointing** recomputes the forward pass in backward. That costs about 30% more compute but frees memory for a bigger micro-batch, and the bigger batch usually wins.
- **When going from 8 to 32 GPUs** at the same global batch, cut grad-accum by 4×. If grad-accum is already 1, either accept a larger global batch (and retune LR) or use TP to cut the data-parallel degree.

**Measured on one A40** (1B model, seq 4096, FSDP on 1 GPU, `results/a40_sweep.jsonl`):

| Micro-batch | Activation ckpt | compile | tok/s | MFU | Peak mem |
|---|---|---|---|---|---|
| 1 | full | no | 4,019 | 24.2% | 27.9 GiB |
| 2 | full | no | 4,996 | 30.1% | 27.9 GiB |
| 4 | full | no | 5,679 | 34.2% | 27.9 GiB |
| 8 | full | no | 6,107 | 36.8% | 27.9 GiB |
| 4 | every 2nd layer | no | 5,457 | 32.9% | 39.1 GiB |
| 2 | none | no | 5,092 | 30.7% | 38.4 GiB |
| **8** | **full** | **yes** | **7,776** | **46.9%** | 27.9 GiB |

These are **single-GPU** numbers. On one GPU there is no inter-GPU communication, so they are an upper bound on what the same settings give at 32 GPUs, not a prediction of it.

What this shows:
- Micro-batch is the biggest single lever: 24% → 37% MFU.
- `torch.compile` adds another 10 points, from 37% to 47%, by fusing the small element-wise kernels (norms, RoPE, SiLU).
- Skipping activation checkpointing did *not* pay off here. It saves recompute but caps the micro-batch at 2.

### 1.5a Data loading

At 32 GPUs each GPU needs a new batch every step; if the CPU can't build it in time, GPUs wait and MFU drops for a reason that is easy to miss.

- **Worker processes** (`--loader-workers`, default 2) build batches in parallel, using PyTorch's `DataLoader`. Each worker reads a disjoint slice of its data-parallel rank's data, with no duplicates (tested).
- **Pinned memory** makes the host-to-device copy asynchronous.
- **`data_wait_frac`**, logged every run, is the share of step time spent waiting for data. Above ~2% means the loader is the bottleneck: add workers or use faster storage.

**Measured on this machine, loading is not a bottleneck:** data wait is 0.1% without workers and 0.0% with them, and throughput is the same.

**A thread was the wrong fix.** A first version loaded data on a background *thread*. It made training **~3% slower**, because the loader thread and the training thread compete for Python's GIL. Worker processes avoid that.

### 1.6 Checkpointing and failure

- **Distributed checkpoint (DCP):** every rank writes its own shards in parallel, and the checkpoint reloads on a different GPU count or dp/tp split. **Measured:** save, resume and export all work.
- **Why it matters at 32 GPUs:** with N GPUs, a hardware failure becomes about N× more likely per hour. Checkpoint often enough that a restart loses minutes, not hours. Asynchronous checkpointing is the next step at larger scale.
- **For serving,** `scripts/export_checkpoint.py` turns DCP shards into one bf16 file.

---

## Part 2. From checkpoint to a served model

### 2.1 Choice: continuous batching

A GPU generating one token for one user is mostly idle: decode reads all the weights to produce one token. Batching many users into each decode step multiplies throughput almost for free.

| Strategy | How | Problem |
|---|---|---|
| No batching | One request at a time | ~1 request/s per GPU |
| Static batching | Wait for N requests, run them together to completion | Short requests wait for the longest one; new requests wait for the whole batch |
| **Continuous batching** (`serve/engine.py`) | Fixed pool of KV-cache slots; new requests join between decode steps; finished ones leave immediately | — this is what vLLM, SGLang and TensorRT-LLM do |

Four different numbers describe serving speed, and they move in different directions as load rises:

| Metric | Meaning | Who feels it |
|---|---|---|
| **Aggregate output throughput** | Output tokens/s summed over all users on one GPU | The operator (cost per token) |
| **TTFT** (time to first token) | Request sent → first token back; includes queueing and prefill | Each user: how long before text appears |
| **ITL / time per output token** | Gap between consecutive tokens for one request | Each user: how fast text streams |
| **Per-request generation speed** | 1 ÷ ITL, tokens/s for one request | Each user |

High aggregate throughput can coexist with poor per-user latency: at 128 users below, aggregate throughput is 3,569 tok/s while each user waits 2.3 s (p95) for the first token and receives about 38 tokens/s.

**Measured** (`serve/bench.py`: 1B model, A40, 512-token prompts, 128-token outputs, closed loop):

| Concurrent users | Req/s | Output tok/s | TTFT p50 / p95 | Time per token p50 | Latency p50 / p95 |
|---|---|---|---|---|---|
| 1 | 0.56 | 71 | 19 / 20 ms | 13.9 ms | 1.78 / 1.88 s |
| 8 | 3.98 | 509 | 88 / 153 ms | 15.0 ms | 1.97 / 2.28 s |
| 32 | 12.58 | 1,610 | 320 / 592 ms | 17.5 ms | 2.49 / 2.80 s |
| 64 | 20.39 | 2,610 | 627 / 1,165 ms | 19.7 ms | 3.11 / 3.26 s |
| 128 | 27.89 | 3,569 | 1,247 / 2,348 ms | 26.2 ms | 4.56 / 4.65 s |

What this shows:
- Batching gives about 50× throughput (71 → 3,569 tok/s) while time per token only grows from 14 to 26 ms.
- **TTFT grows with load** because prefills run one at a time between decode steps. That is prefill/decode interference, and §3.3 covers the fixes.
- **One bug found while measuring.** Grouped-query attention with a padding mask sent PyTorch's attention onto a slow path that copied K/V for every head, which took 88% of GPU time. Folding the query heads into the sequence dimension removed the copy: 765 → 2,610 tok/s at 64 users. Profile before scaling out.

### 2.2 The serving SLO (service-level objective)

Choose these before sizing anything:

| SLO | Target (assumed) | Why |
|---|---|---|
| TTFT p95 (time to first token) | ≤ 1 s | With streaming, this is the wait the user notices |
| Time per output token p50 | ≤ 30 ms (≈ 33 tok/s) | Faster than people read |
| Availability | 99.9% (≈ 43 min/month down) | Realistic for a product at this stage |

**KV-cache memory is checked before it is allocated** (`plan_kv_slots` in `serve/engine.py`):

- **What is checked:** slots × max length × KV bytes per token, plus prefill/decode workspace and a 10% reserve, against free GPU memory after the weights are loaded. A configuration that doesn't fit is refused with the maximum that does.
- **Measured:** 64 slots × 128k tokens needs 263 GiB, but 41 GiB is free, so at most 7 slots fit.
- **Memory is not the limit that matters here.** On the A40, memory allows 256 slots of 640 tokens, but latency breaks the SLO well before that. The server therefore defaults to the SLO operating point, 32 slots; `--max-slots 0` means "as many as memory allows".

From the table, **32 concurrent requests per A40** meets the SLO with headroom (TTFT p95 0.6 s, 17.5 ms/token) and serves **≈ 12.5 req/s per GPU**. Plan at 70% of that, which gives **≈ 9 req/s per GPU**, to absorb bursts.

**9 req/s per GPU is not a property of the GPU.** It holds only for this combination:

- **Model:** 1B parameters, bf16, random weights.
- **Requests:** 512-token prompts and 128-token outputs.
- **Engine and batching:** this repo's engine at 32 concurrent requests.
- **Latency target:** the SLO above.
- **GPU:** one A40.

Change any of these and the number changes. Longer outputs, a bigger model, a stricter TTFT target, or a different engine (vLLM) all give a different figure. Re-measure with `serve/bench.py` for the real model and traffic before sizing.

### 2.3 Capacity formula

```
peak req/s       = users × requests per user per day ÷ 86,400 × peak-to-average ratio
in-flight        = peak req/s × average latency          (Little's law)
GPUs for traffic = peak req/s ÷ planned req/s per GPU
GPUs to deploy   = GPUs for traffic + redundancy (N+1 or N+2) + regions
```

Workload assumptions (replace with your own analytics):

| Assumption | Value |
|---|---|
| "Users" | daily active users |
| Requests per user per day | 10 |
| Prompt / output length | 512 / 128 tokens (as benchmarked) |
| Peak-to-average traffic | 3× |
| Model | the 1B model trained here, on A40-class GPUs |

For a bigger model, rerun `serve/bench.py` with that model on the target GPU and plug in its req/s. An 8B model needs about 8× the FLOPs and memory traffic per token, so expect several times fewer req/s per GPU.

---

## Part 3. Serving 50,000 users

### 3.1 Sizing

| Quantity | Value |
|---|---|
| Requests/day | 50,000 × 10 = 500,000 |
| Average req/s | 500,000 ÷ 86,400 ≈ **5.8** |
| Peak req/s (3×) | ≈ **17** |
| In-flight at peak | 17 × ~2.5 s ≈ **45 requests** |
| GPUs for peak traffic | 17 ÷ 9 ≈ 1.9 → **2** |
| **GPUs to deploy** | **3, all serving traffic** (N+1) |

All three GPUs are active; none sits idle as a cold spare. N+1 means the pool still meets peak demand with any one GPU down:

| GPUs healthy | Planned capacity | Peak demand 17 req/s |
|---|---|---|
| 3 | 27 req/s | met; each GPU runs at ~6 req/s, well inside the SLO |
| 2 (one failed, or one being deployed) | 18 req/s | met, with little headroom |
| 1 | 9 req/s | **not met**: admission control rejects the excess (429) to protect latency for admitted users |

At this size the system is small and the main risk is operational. A crashed GPU must not take the product down, and a bad deploy must not reach every user at once.

### 3.1a GPU health management

The routing layer only works if it knows which GPUs are healthy. A **worker manager** (a small service, or Kubernetes readiness probes plus the router's own checks) owns this:

1. **Registration:** a replica joins the routing pool only after its weights are loaded and a test generation succeeds (readiness, not just "process is up").
2. **Health checks:**
   - liveness: `/health`, which reports whether the engine loop is alive
   - readiness: a tiny generation every few seconds
   - load signals from `/metrics`: queue depth and active slots
3. **Removal:** after N failed checks, or a CUDA/NCCL error, or a stuck engine loop (no decode steps while requests are queued), the router stops sending new requests to that replica.
4. **In-flight requests on a failed GPU:**
   - **No token streamed yet:** retry transparently on another replica. Safe, because nothing reached the user.
   - **Tokens already streamed:** the KV cache is lost with the GPU and cannot be moved. Resume on another replica by prefilling *prompt + tokens already sent* and continuing; or end the stream with a retryable error and let the client resend. Resuming costs one extra prefill, and with greedy decoding the continuation is identical.
   - **Retry budget:** at most one retry per request, so a bad request that crashes GPUs cannot take down the whole pool.
5. **Queue redistribution:** requests still waiting in the failed replica's queue go back to the router and are re-assigned by least-outstanding-requests.
6. **Recovery:** restart the process (or replace the node), reload weights, pass readiness, rejoin the pool. Alert if a replica fails repeatedly.

### 3.2 Architecture

```
            users
              │  HTTPS (streaming responses, SSE)
      ┌───────▼────────┐
      │ Load balancer  │  managed cloud LB, TLS termination
      └───────┬────────┘
      ┌───────▼────────┐      ┌────────────┐
      │  API service   │◀────▶│ Redis      │ rate limits, short sessions
      │ (stateless,×2) │      └────────────┘
      │ auth, quotas,  │      ┌────────────┐
      │ prompt build,  │◀────▶│ PostgreSQL │ users, conversations (1 primary + 1 standby)
      │ routing        │      └────────────┘
      └───────┬────────┘
      ┌───────▼─────────────────────────┐
      │ Model replicas: 3 × (1 GPU,      │  each: inference engine with continuous
      │ 1 engine)  least-outstanding-    │  batching; health-checked; weights pulled
      │ requests routing                 │  from object storage at start
      └──────────────────────────────────┘
      Metrics: Prometheus + Grafana · Logs: central log store · Alerts on SLOs
```

### 3.3 Design choices at 50k

| Area | Choice | Why |
|---|---|---|
| Inference engine | **vLLM or SGLang in production** (this repo's engine for learning/benchmarking) | Paged KV memory, chunked prefill, prefix caching and CUDA graphs. Same continuous-batching loop, years of tuning on top |
| Replica = 1 GPU | 1B model fits easily on one GPU | No TP needed for serving; simpler failure domain |
| Routing | **Least outstanding requests**, not round-robin | Requests differ in length; round-robin piles work on one replica |
| Streaming | Server-sent events from engine to user | TTFT becomes the perceived latency; users see output in ~0.3–0.6 s |
| Admission control | Bounded queue per replica; return 429/"busy, retry" when full | Protects latency for admitted users instead of slowing everyone |
| Rate limits | Per-user token bucket in Redis | One heavy user (or script) can't exhaust the fleet |
| Prefill interference | **Chunked prefill** (vLLM flag) | Long prompts are split and interleaved with decode, so TTFT stops growing with load (the effect measured in §2.1) |
| Deploys | Rolling, one replica at a time, with health checks; keep the previous model version | N+1 capacity means one replica can be out during deploy |
| Platform | Managed Kubernetes with one GPU node pool, or 3 GPU VMs behind a managed LB | Either works at 3 GPUs; pick what the team can operate |
| Data | One PostgreSQL primary + standby; conversation history in Postgres | 500k writes/day is ~6/s on average, trivial for Postgres |
| Autoscaling | **Not yet**: a fixed pool of 3 | GPU cold start (provision + load weights) takes minutes; at 3 GPUs a fixed pool is cheaper to operate than autoscaling |
| Observability | TTFT, time/token, queue depth, KV-cache use, GPU util, error rate per replica | Queue depth and KV-cache use predict SLO breaches before users see them |

---

## Part 4. Serving 5,00,000 users (10×)

### 4.1 Sizing

| Quantity | Value |
|---|---|
| Requests/day | 5,00,000 × 10 = 50,00,000 (5 million) |
| Average req/s | ≈ **58** |
| Peak req/s (3×) | ≈ **174** |
| In-flight at peak | ≈ **430 requests** |
| GPUs for peak traffic | 174 ÷ 9 ≈ **20** |

**Regional redundancy is a business decision with two valid answers.** Sizing each region for only part of the traffic means a region outage is a *partial* outage, not a failover:

| Option | GPUs at peak | Normal operation | If one region fails at peak |
|---|---|---|---|
| **A. Full failover** | 2 × 20 = **40** (+1 per region for N+1 inside the surviving region → 42) | Each region ~50% loaded | Surviving region serves **100%** of traffic within SLO |
| **B. Degraded failover** | 2 × 14 = **28** | Each region ~70% loaded | Surviving region serves **~70%** of peak traffic; the other ~30% is shed by priority (free tier throttled or rejected first, paid tier kept) |

Option A costs about 43% more GPUs at peak to cover an event that is rare and usually short. Option B is cheaper but must be designed and tested as a real mode: priority admission, clear "high demand" responses, and alerts.

**Recommendation:** start with **B (28 GPUs)** plus three mitigations:

1. **Off-peak outages lose nothing.** A region failing outside peak hours sheds nothing, because 14 GPUs cover more than off-peak demand.
2. **Autoscale the survivor.** During an outage, scale the surviving region toward 20 GPUs, with reserved capacity or a capacity agreement so GPUs are actually obtainable during a cloud-wide incident.
3. **Move to A when the business requires it.** That happens when an outage hitting 30% of users at peak is unacceptable, for example under paid SLAs.

Whichever option is chosen must be written in the SLO, so "two regions" is not mistaken for full redundancy.

GPUs now dominate cost, so efficiency work pays for itself. Every 10% more req/s per GPU saves about 2–3 GPUs.

### 4.2 What changes from 50k

| Area | Choice at 5 lakh | Why it is needed now |
|---|---|---|
| **Regions** | 2 regions, active-active; sized by Option A or B above | A region outage must not be a full outage; users also get lower network latency |
| **Global traffic manager** | A global load balancer (anycast or DNS-based with health checks) that: sends users to the nearest healthy region; health-checks each region end to end (a real generation, not just a ping); moves traffic away within ~1 minute of a regional failure; enforces a **per-region capacity cap**, so a failover doesn't overload the survivor beyond what its admission control can shed cleanly | Two regions give no availability without something that detects a failure and moves traffic |
| **Autoscaling** | Scale on several signals together: **queue wait time** (age of the oldest request, which matters more than queue length), **TTFT p95**, active sequences per GPU, **KV-cache utilisation**, request arrival rate (to scale *ahead* of a ramp), and GPU utilisation as a sanity check. Keep a **warm pool** of 2–3 GPUs per region with weights preloaded | Queue length alone misleads: 50 short requests and 50 long ones are very different loads. Daily traffic swings ~3×, so a fixed peak-sized fleet wastes ~half its GPU-hours. Cold start takes minutes, so scale ahead of demand |
| **Prefix caching + cache-aware routing** | Route a conversation to the replica that already holds its prefix in KV cache (consistent hashing on conversation id), with fallback below | Multi-turn chats resend the whole history; reusing cached prefixes cuts prefill work and TTFT sharply |
| **Prefill/decode disaggregation** | Optional: separate prefill GPUs and decode GPUs (vLLM/SGLang/Dynamo support it) | At this scale, prompt-heavy traffic makes prefill bursts hurt decode latency; separating them makes TTFT and time-per-token independently tunable |
| **Quantization** | FP8 weights (and KV cache) on GPUs that support it (H100/L40S class), after an eval check | Typically ~1.5–2× more throughput per GPU; must pass the same quality evals before rollout |
| **Speculative decoding** | A small draft model proposes tokens, the main model verifies several at once | Cuts time per token at low/medium load; validate the gain on real traffic |
| **Request tiers** | Priority queues (paid > free), per-tier rate limits; free tier degraded first under overload | Overload is now a normal event at peaks, so the system needs a policy for who waits |
| **Async work** | Kafka (or a managed queue) for logging, analytics, safety review, billing events | Keeps the request path short; analytics never slows generation |
| **Data layer** | PostgreSQL with read replicas; partition conversations by user id (or a managed distributed SQL/NoSQL store); Redis cluster | ~60 writes/s average, ~200 at peak, plus growing history. Partitioning by user keeps one user's data on one shard |
| **Model rollout** | Canary: 1% → 10% → 100% per region, with automatic rollback on SLO or eval regression | A bad model version reaching 5 lakh users at once is the biggest risk |
| **GPU mix** | Benchmark A40 vs L40S vs H100 per **cost per 1M output tokens**, not per GPU-hour | A faster, pricier GPU is often cheaper per token at high utilisation |
| **Safety and abuse** | Input/output filters, per-account anomaly detection, CAPTCHA/proof-of-work on suspicious signups | At this size, scripted abuse is a real share of traffic and cost |
| **On-call** | SLO-based alerts (error-budget burn), runbooks, load tests before launches | 99.9% across two regions needs a practised response |

### 4.2a Conversation history versus KV cache

Cache-aware routing depends on keeping two different things apart:

| | Conversation history | KV cache |
|---|---|---|
| What it is | The text (tokens) of all turns | The model's internal attention state for those tokens |
| Where it lives | PostgreSQL / database, replicated | GPU memory of one replica |
| Durability | Durable: the source of truth | Transient: lost on restart, eviction, failover, or deploy |
| Can it be rebuilt? | — | Yes, always: prefill the history again |

So the KV cache is only an optimisation, and every request must work without it. The fallback rules:

- **Preferred replica unhealthy or full:** route to another replica in the region, which rebuilds the KV cache by prefilling the history from the database. The cost is a slower first token for that turn, not an error.
- **Conversation moves to another region** (failover, or the user travels): same rule, because history is replicated across regions while KV cache is not.
- **KV cache evicted under memory pressure:** same rule. Engines like vLLM detect a missing prefix and prefill it again automatically.
- **Consistent hashing:** use it, so adding or removing a replica remaps only ~1/N of conversations instead of all of them.

### 4.3 Architecture at 5 lakh

```
                        users (GeoDNS / anycast)
              ┌──────────────────┴───────────────────┐
        Region A                                Region B   (same layout)
   ┌──────────────┐
   │ LB + WAF     │  TLS, bot protection
   └──────┬───────┘
   ┌──────▼───────┐   ┌──────────────┐   ┌────────────────────┐
   │ API gateway  │──▶│ Redis cluster│   │ PostgreSQL         │
   │ (autoscaled) │   │ limits, sess.│   │ primary + replicas,│
   │ auth, tiers, │   └──────────────┘   │ partitioned by user│
   │ prompt build │──────────────────────▶└────────────────────┘
   └──────┬───────┘
   ┌──────▼────────────────────────────┐
   │ Router: cache-aware (conversation │
   │ id → replica), least-loaded       │
   └──────┬────────────────────────────┘
   ┌──────▼──────────────┐   ┌───────────────────────┐
   │ Prefill pool (GPUs) │──▶│ Decode pool (GPUs)    │  (or mixed pool with
   └─────────────────────┘   │ continuous batching,  │   chunked prefill)
                             │ prefix cache, FP8     │
                             └───────────────────────┘
   Autoscaler (queue depth, KV use) · warm GPU pool · Kafka → analytics/safety
   Model registry → canary rollout per region · Prometheus/Grafana · tracing
```

### 4.4 Cost model

```
GPU-hours/day ≈ Σ over hours (GPUs needed that hour)      with autoscaling
cost per 1M output tokens = GPU $/hour ÷ (output tok/s per GPU × 3600 ÷ 1e6)
```

With the measured 1,610 output tok/s per A40 at the SLO operating point, one
A40 produces about 5.8M output tokens per hour. Divide your GPU's hourly
price by 5.8 to get the cost per 1M tokens on this engine; production engines
and FP8 usually raise tokens per GPU-hour, so measure them the same way.

---

## Part 5. Summary of decisions

| Stage | Decision | Main reason |
|---|---|---|
| Training | FSDP across nodes, TP=2 inside nodes | TP needs NVLink; FSDP traffic overlaps with compute |
| Training | Sequence + loss parallelism, chunked loss | Activation and logits memory, which allows bigger micro-batches |
| Training | Micro-batch up, full activation checkpointing, `torch.compile` | Measured 24% → 47% MFU on one A40 |
| Training | Prefetch, last block unsharded, grad sync on last micro-step | Hide communication, which is where 8→32 scaling efficiency is lost |
| Training | Distributed checkpoints, export to one file | Fast restarts; single artifact for serving |
| Training | Global batch fixed in tokens (grad-accum derived), LR warmup + cosine, LR rescaled and resume checked if the batch changes | Hardware layout must never change what the model learns |
| Training | DataLoader worker processes, pinned memory, data-wait logged | Loader bottlenecks become visible; threads lost ~3% to the GIL |
| Serving | KV-cache size checked against free GPU memory at startup; default slots set by the latency SLO, not memory | Fail fast on impossible configs; memory allows 8× more slots than latency does |
| Serving | Continuous batching engine (vLLM/SGLang in production) | ~50× throughput over one-at-a-time |
| 50k users | 3 GPUs, all serving (N+1), one region, fixed pool, least-loaded routing, worker manager for health checks and failover, chunked prefill, streaming | Small fleet: keep it simple and reliable |
| 5 lakh users | 2 active-active regions behind a global traffic manager: **28 GPUs with degraded failover** (~70% of peak served if a region fails) or **40–42 GPUs for full failover**; autoscaling on queue wait, TTFT and KV use with a warm pool; cache-aware routing that falls back to rebuilding KV from stored history; FP8, priority tiers, canary rollouts | GPU cost and failure blast radius now dominate |

All GPU counts rest on the measured ≈ 9 req/s per A40 for a 1B model, 512/128-token requests and this SLO (§2.2), plus the assumed traffic profile. Re-measure before using them for a different model or workload.
