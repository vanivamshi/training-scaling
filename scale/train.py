"""Train (or benchmark) a Llama-style model with FSDP + tensor parallelism.

    # 1 node, 8 GPUs: TP=2 inside pairs, FSDP over 4
    torchrun --nproc_per_node 8 -m scale.train --model 8b --tp 2 --micro-batch 2 --grad-accum 4 --steps 30

    # 4 nodes (32 GPUs): see scripts/launch_slurm.sh

Global batch: give --global-batch-tokens and grad-accum is derived from it
(micro_batch * grad_accum * dp * seq_len = global batch), so changing the GPU
count or micro-batch never changes what the model trains on. --grad-accum is
for throughput benchmarks only. dp = world_size / tp.

LR: linear warmup (--lr-warmup-steps) then cosine decay to --min-lr. If the
global batch differs from --lr-reference-batch-tokens, the peak LR is
rescaled by --lr-scaling (sqrt by default).

Each run appends one JSON line of throughput/MFU/memory to --results, which
scripts/scaling_report.py turns into a scaling-efficiency table.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import loss_parallel

from .data import make_loader
from .flops import mfu, peak_tflops_for, train_flops_per_token
from .model import Transformer, config_from_preset
from .parallel import ParallelConfig, build_mesh, parallelize
from .schedule import lr_at, resolve_grad_accum, scale_lr


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="1b")
    ap.add_argument("--vocab-size", type=int, default=128_256)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=1, help="sequences per DP rank per micro-step")
    ap.add_argument("--global-batch-tokens", type=int, default=None,
                    help="fixed global batch; grad-accum is derived from it")
    ap.add_argument("--grad-accum", type=int, default=None,
                    help="set directly (benchmarks only); default 1 if no global batch")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup-steps", type=int, default=5, help="excluded from throughput timing")
    ap.add_argument("--lr", type=float, default=3e-4, help="peak LR at the reference batch")
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--lr-warmup-steps", type=int, default=None, help="default: 2%% of steps (min 1)")
    ap.add_argument("--lr-reference-batch-tokens", type=int, default=None,
                    help="global batch the --lr was tuned for; default: this run's global batch")
    ap.add_argument("--lr-scaling", default="sqrt", choices=["none", "sqrt", "linear"])
    ap.add_argument("--ac", default="full", choices=["none", "full", "every2"])
    ap.add_argument("--no-sp", action="store_true", help="disable sequence parallelism")
    ap.add_argument("--no-loss-parallel", action="store_true")
    ap.add_argument("--no-reshard-after-forward", action="store_true")
    ap.add_argument("--prefetch-depth", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--data", default=None, help="token file (uint32); default synthetic")
    ap.add_argument("--loader-workers", type=int, default=2,
                    help="worker processes reading --data (pinned memory, async copy); 0 = in-process")
    ap.add_argument("--peak-tflops", type=float, default=None)
    ap.add_argument("--results", default="results/bench.jsonl")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def init_dist(device: str) -> tuple[int, int]:
    if "RANK" not in os.environ:  # plain `python -m`: single process
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1",
                          MASTER_PORT=os.environ.get("MASTER_PORT", "29511"))
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    if device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    return dist.get_rank(), dist.get_world_size()


def build(args, world: int, device: str):
    pc = ParallelConfig(
        dp=world // args.tp, tp=args.tp, sequence_parallel=not args.no_sp,
        loss_parallel=not args.no_loss_parallel, activation_checkpointing=args.ac,
        mixed_precision=device == "cuda", reshard_after_forward=not args.no_reshard_after_forward,
        prefetch_depth=args.prefetch_depth, compile=args.compile,
    )
    if pc.dp * pc.tp != world:
        raise ValueError(f"world {world} not divisible by tp {args.tp}")
    if pc.sequence_parallel and pc.tp > 1 and args.seq_len % pc.tp:
        raise ValueError("seq_len must be divisible by tp with sequence parallelism")
    mesh = build_mesh(pc, device)
    cfg = config_from_preset(args.model, vocab_size=args.vocab_size, max_seq_len=args.seq_len)
    # Build on the meta device (no memory), shard, then materialise only the local shards.
    with torch.device("meta"):
        model = Transformer(cfg)
    parallelize(model, mesh, pc)
    model.to_empty(device=device)
    model.init_weights(args.seed)
    return model, mesh, pc, cfg


def loss_and_backward(logits, labels, use_loss_parallel: bool, scale: float):
    # With loss parallelism the logits stay sharded over the vocab; forward and
    # backward of the loss must both run inside the loss_parallel() context.
    with loss_parallel() if use_loss_parallel else nullcontext():
        loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
        (loss * scale).backward()
    return loss


def main(argv=None) -> dict | None:
    args = parse_args(argv)
    device = args.device
    rank, world = init_dist(device)
    is_main = rank == 0
    model, mesh, pc, cfg = build(args, world, device)
    dp_rank = mesh["dp"].get_local_rank()
    lp = pc.tp > 1 and pc.loss_parallel

    # ---- batch and LR: decided before anything else touches them ----
    if args.global_batch_tokens is not None:
        if args.grad_accum is not None:
            raise ValueError("give --global-batch-tokens or --grad-accum, not both")
        grad_accum = resolve_grad_accum(args.global_batch_tokens, args.micro_batch, pc.dp, args.seq_len)
    else:
        grad_accum = args.grad_accum or 1
    tokens_per_step = args.micro_batch * grad_accum * pc.dp * args.seq_len
    ref_batch = args.lr_reference_batch_tokens or tokens_per_step
    peak_lr = scale_lr(args.lr, ref_batch, tokens_per_step, args.lr_scaling)
    min_lr = args.min_lr * peak_lr / args.lr
    lr_warmup = args.lr_warmup_steps if args.lr_warmup_steps is not None else max(1, args.steps // 50)

    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1,
                            foreach=True)
    data = make_loader(args.data, cfg.vocab_size, args.seq_len, args.micro_batch, dp_rank, pc.dp, device,
                       args.loader_workers, args.seed)

    start_step = 0
    if args.ckpt_dir and Path(args.ckpt_dir, ".metadata").exists():
        meta = load_checkpoint(model, opt, args.ckpt_dir)
        start_step = meta["step"]
        if is_main and meta["global_batch_tokens"] and meta["global_batch_tokens"] != tokens_per_step:
            same_lr = abs(meta["peak_lr"] - peak_lr) < 1e-12
            print(f"WARNING: resuming with global batch {tokens_per_step:,} tokens; the checkpoint was "
                  f"trained with {meta['global_batch_tokens']:,}. "
                  + ("The peak LR is unchanged, which changes the training dynamics: pass "
                     "--lr-reference-batch-tokens to rescale it, or keep the old global batch."
                     if same_lr else f"Peak LR rescaled {meta['peak_lr']:.2e} -> {peak_lr:.2e} "
                     f"({args.lr_scaling} rule)."), flush=True)

    total_params = sum(p.numel() for p in model.parameters())  # DTensor.numel() is the global size
    flops_tok = train_flops_per_token(total_params - cfg.vocab_size * cfg.dim, cfg.n_layers, cfg.dim,
                                      args.seq_len)
    peak = args.peak_tflops or (peak_tflops_for(torch.cuda.get_device_name()) if device == "cuda" else 1.0)
    if is_main:
        print(f"model {args.model}: {total_params/1e9:.2f}B params | world {world} = dp {pc.dp} x tp {pc.tp} | "
              f"global batch {tokens_per_step:,} tokens (micro {args.micro_batch} x accum {grad_accum} x "
              f"dp {pc.dp} x seq {args.seq_len}) | peak LR {peak_lr:.2e}, warmup {lr_warmup}, cosine to "
              f"{min_lr:.2e} | AC {pc.activation_checkpointing} | SP {pc.sequence_parallel} | "
              f"loader workers {args.loader_workers if args.data else 'n/a (synthetic)'} | peak {peak} TFLOPS/GPU", flush=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, losses, waits = [], [], []
    for step in range(start_step, args.steps):
        lr = lr_at(step, peak_lr, min_lr, lr_warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        wait0 = data.wait_s
        step_loss = torch.zeros((), device=device)
        for micro in range(grad_accum):
            x, y = next(data)
            # Batch tuning: only reduce-scatter gradients on the last micro-step.
            model.set_requires_gradient_sync(micro == grad_accum - 1)
            if pc.tp > 1:
                loss = loss_and_backward(model(x), y, lp, 1.0 / grad_accum)
            else:
                loss = model(x, labels=y)  # chunked loss, no full logits
                (loss / grad_accum).backward()
            ml = loss.detach()
            step_loss += (ml.full_tensor() if isinstance(ml, DTensor) else ml) / grad_accum
        # Mean over the whole global batch: average the per-rank step losses across dp.
        dist.all_reduce(step_loss)
        step_loss /= world  # tp ranks hold identical values, so dividing by world = mean over dp
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if isinstance(gnorm, DTensor):
            gnorm = gnorm.full_tensor()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        losses.append(step_loss.item())
        if step >= args.warmup_steps:
            times.append(dt)
            waits.append(data.wait_s - wait0)
        if is_main and (step % 5 == 0 or step == args.steps - 1):
            tps = tokens_per_step / dt
            print(f"step {step:4d} loss {losses[-1]:.4f} lr {lr:.2e} gnorm {gnorm.item():.2f} {dt*1000:7.0f} ms "
                  f"{tps:,.0f} tok/s  {tps/world:,.0f} tok/s/gpu  MFU {mfu(tps/world, flops_tok, peak):.1%}",
                  flush=True)
        if args.ckpt_dir and args.save_every and (step + 1) % args.save_every == 0:
            save_checkpoint(model, opt, args.ckpt_dir, step + 1, tokens_per_step, peak_lr)

    result = None
    if times:
        # Median step time: robust to the occasional slow step (GC, network hiccup).
        med = sorted(times)[len(times) // 2]
        tps = tokens_per_step / med
        mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        mem_t = torch.tensor([mem], device=device)
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
        result = {
            "tag": args.tag, "model": args.model, "params_b": round(total_params / 1e9, 3),
            "world": world, "dp": pc.dp, "tp": pc.tp, "seq_len": args.seq_len,
            "micro_batch": args.micro_batch, "grad_accum": grad_accum, "peak_lr": peak_lr,
            "global_batch_tokens": tokens_per_step, "ac": pc.activation_checkpointing,
            "sp": pc.sequence_parallel, "prefetch_depth": pc.prefetch_depth, "compile": pc.compile,
            "reshard_after_forward": pc.reshard_after_forward,
            "step_time_s": med, "tokens_per_s": tps, "tokens_per_s_per_gpu": tps / world,
            "mfu": mfu(tps / world, flops_tok, peak), "peak_tflops": peak,
            "max_mem_gib": mem_t.item(), "final_loss": losses[-1],
            # Share of step time spent waiting for data (0 = loader fully hidden).
            "data_wait_frac": (sorted(waits)[len(waits) // 2] / med) if waits else 0.0,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        }
        if is_main:
            Path(args.results).parent.mkdir(parents=True, exist_ok=True)
            with open(args.results, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"median step {med*1000:.0f} ms | {tps/world:,.0f} tok/s/gpu | MFU {result['mfu']:.1%} | "
                  f"peak mem {result['max_mem_gib']:.1f} GiB | data wait {result['data_wait_frac']:.1%}",
                  flush=True)
    if args.ckpt_dir:
        save_checkpoint(model, opt, args.ckpt_dir, args.steps, tokens_per_step, peak_lr)
    dist.destroy_process_group()
    return result


def save_checkpoint(model, opt, path: str, step: int, global_batch_tokens: int = 0, peak_lr: float = 0.0) -> None:
    """Distributed checkpoint: every rank writes its own shards in parallel.
    Reloadable on a different number of GPUs or a different dp/tp split."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    msd, osd = get_state_dict(model, opt)
    dcp.save({"model": msd, "optim": osd, "step": torch.tensor(step),
              # Recorded so a resume with a different batch or LR is detected.
              "global_batch_tokens": torch.tensor(global_batch_tokens), "peak_lr": torch.tensor(peak_lr, dtype=torch.float64)},
             checkpoint_id=path)


def load_checkpoint(model, opt, path: str) -> dict:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    msd, osd = get_state_dict(model, opt)
    state = {"model": msd, "optim": osd, "step": torch.tensor(0),
             "global_batch_tokens": torch.tensor(0), "peak_lr": torch.tensor(0.0, dtype=torch.float64)}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return {"step": int(state["step"]), "global_batch_tokens": int(state["global_batch_tokens"]),
            "peak_lr": float(state["peak_lr"])}


if __name__ == "__main__":
    main()
