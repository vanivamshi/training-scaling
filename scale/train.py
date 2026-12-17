"""Train (or benchmark) a Llama-style model with FSDP + tensor parallelism.

    # 1 node, 8 GPUs: TP=2 inside pairs, FSDP over 4
    torchrun --nproc_per_node 8 -m scale.train --model 8b --tp 2 --micro-batch 2 --grad-accum 4 --steps 30

    # 4 nodes (32 GPUs): see scripts/launch_slurm.sh

Global batch (tokens) = micro_batch * grad_accum * dp * seq_len.
dp defaults to world_size / tp.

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

from .data import MemmapTokens, SyntheticTokens
from .flops import mfu, peak_tflops_for, train_flops_per_token
from .model import Transformer, config_from_preset
from .parallel import ParallelConfig, build_mesh, parallelize


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="1b")
    ap.add_argument("--vocab-size", type=int, default=128_256)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=1, help="sequences per DP rank per micro-step")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup-steps", type=int, default=5, help="excluded from throughput timing")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ac", default="full", choices=["none", "full", "every2"])
    ap.add_argument("--no-sp", action="store_true", help="disable sequence parallelism")
    ap.add_argument("--no-loss-parallel", action="store_true")
    ap.add_argument("--no-reshard-after-forward", action="store_true")
    ap.add_argument("--prefetch-depth", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--data", default=None, help="token file (uint32); default synthetic")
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

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
                            foreach=True)
    if args.data:
        data = iter(MemmapTokens(args.data, args.seq_len, args.micro_batch, dp_rank, pc.dp, seed=args.seed))
    else:
        data = iter(SyntheticTokens(cfg.vocab_size, args.seq_len, args.micro_batch, dp_rank, args.seed))

    start_step = 0
    if args.ckpt_dir and Path(args.ckpt_dir, ".metadata").exists():
        start_step = load_checkpoint(model, opt, args.ckpt_dir)

    total_params = sum(p.numel() for p in model.parameters())  # DTensor.numel() is the global size
    flops_tok = train_flops_per_token(total_params - cfg.vocab_size * cfg.dim, cfg.n_layers, cfg.dim,
                                      args.seq_len)
    tokens_per_step = args.micro_batch * args.grad_accum * pc.dp * args.seq_len
    peak = args.peak_tflops or (peak_tflops_for(torch.cuda.get_device_name()) if device == "cuda" else 1.0)
    if is_main:
        print(f"model {args.model}: {total_params/1e9:.2f}B params | world {world} = dp {pc.dp} x tp {pc.tp} | "
              f"global batch {tokens_per_step:,} tokens | AC {pc.activation_checkpointing} | "
              f"SP {pc.sequence_parallel} | peak {peak} TFLOPS/GPU", flush=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for step in range(start_step, args.steps):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for micro in range(args.grad_accum):
            x, y = next(data)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # Batch tuning: only reduce-scatter gradients on the last micro-step.
            model.set_requires_gradient_sync(micro == args.grad_accum - 1)
            if pc.tp > 1:
                loss = loss_and_backward(model(x), y, lp, 1.0 / args.grad_accum)
            else:
                loss = model(x, labels=y)  # chunked loss, no full logits
                (loss / args.grad_accum).backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if isinstance(gnorm, DTensor):
            gnorm = gnorm.full_tensor()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        lv = loss.detach()
        if isinstance(lv, DTensor):
            lv = lv.full_tensor()
        losses.append(lv.item())
        if step >= args.warmup_steps:
            times.append(dt)
        if is_main and (step % 5 == 0 or step == args.steps - 1):
            tps = tokens_per_step / dt
            print(f"step {step:4d} loss {losses[-1]:.4f} gnorm {gnorm.item():.2f} {dt*1000:7.0f} ms "
                  f"{tps:,.0f} tok/s  {tps/world:,.0f} tok/s/gpu  MFU {mfu(tps/world, flops_tok, peak):.1%}",
                  flush=True)
        if args.ckpt_dir and args.save_every and (step + 1) % args.save_every == 0:
            save_checkpoint(model, opt, args.ckpt_dir, step + 1)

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
            "micro_batch": args.micro_batch, "grad_accum": args.grad_accum,
            "global_batch_tokens": tokens_per_step, "ac": pc.activation_checkpointing,
            "sp": pc.sequence_parallel, "prefetch_depth": pc.prefetch_depth, "compile": pc.compile,
            "reshard_after_forward": pc.reshard_after_forward,
            "step_time_s": med, "tokens_per_s": tps, "tokens_per_s_per_gpu": tps / world,
            "mfu": mfu(tps / world, flops_tok, peak), "peak_tflops": peak,
            "max_mem_gib": mem_t.item(), "final_loss": losses[-1],
            "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        }
        if is_main:
            Path(args.results).parent.mkdir(parents=True, exist_ok=True)
            with open(args.results, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"median step {med*1000:.0f} ms | {tps/world:,.0f} tok/s/gpu | MFU {result['mfu']:.1%} | "
                  f"peak mem {result['max_mem_gib']:.1f} GiB", flush=True)
    if args.ckpt_dir:
        save_checkpoint(model, opt, args.ckpt_dir, args.steps)
    dist.destroy_process_group()
    return result


def save_checkpoint(model, opt, path: str, step: int) -> None:
    """Distributed checkpoint: every rank writes its own shards in parallel.
    Reloadable on a different number of GPUs or a different dp/tp split."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    msd, osd = get_state_dict(model, opt)
    dcp.save({"model": msd, "optim": osd, "step": torch.tensor(step)}, checkpoint_id=path)


def load_checkpoint(model, opt, path: str) -> int:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    msd, osd = get_state_dict(model, opt)
    state = {"model": msd, "optim": osd, "step": torch.tensor(0)}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return int(state["step"])


if __name__ == "__main__":
    main()
