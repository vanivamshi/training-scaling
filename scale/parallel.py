"""2D parallelism: tensor parallel (TP) inside a node, FSDP across the data-parallel dim.

Mesh layout: (dp, tp) with tp as the inner, fastest-varying dim, so the ranks of
one TP group are consecutive and land on the same node (NVLink). TP does an
all-reduce/reduce-scatter in every layer, so it must stay on the fastest links;
FSDP's all-gather/reduce-scatter happen once per block and overlap with
compute, so they tolerate the slower inter-node network.

Order matters: TP first (turns weights into DTensors sharded on the tp mesh),
then activation checkpointing, then FSDP on the dp mesh (shards them again,
giving 2D DTensors), then build the optimiser.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)


@dataclass
class ParallelConfig:
    dp: int = 1
    tp: int = 1
    sequence_parallel: bool = True     # shard norms/residual activations along sequence inside TP
    loss_parallel: bool = True         # compute cross-entropy on vocab-sharded logits (no all-gather)
    activation_checkpointing: str = "full"   # none | full | every2 (selective)
    mixed_precision: bool = True       # bf16 params/compute, fp32 gradient reduction
    reshard_after_forward: bool = True # False = ZeRO-2-like: more memory, less all-gather in backward
    prefetch_depth: int = 1            # FSDP forward/backward prefetch of the next N blocks
    compile: bool = False


def build_mesh(pc: ParallelConfig, device_type: str = "cuda") -> DeviceMesh:
    return init_device_mesh(device_type, (pc.dp, pc.tp), mesh_dim_names=("dp", "tp"))


def apply_tp(model: nn.Module, tp_mesh: DeviceMesh, pc: ParallelConfig) -> None:
    cfg = model.cfg
    tp = tp_mesh.size()
    if cfg.n_heads % tp or cfg.n_kv_heads % tp:
        raise ValueError(f"n_heads {cfg.n_heads} and n_kv_heads {cfg.n_kv_heads} must divide tp={tp}")
    sp = pc.sequence_parallel
    seq = Shard(1) if sp else Replicate()

    top = {
        "tok_embeddings": RowwiseParallel(input_layouts=Replicate(), output_layouts=seq),
        "output": ColwiseParallel(
            input_layouts=seq,
            output_layouts=Shard(-1) if pc.loss_parallel else Replicate(),
            use_local_output=not pc.loss_parallel,
        ),
    }
    if sp:
        top["norm"] = SequenceParallel()
    parallelize_module(model, tp_mesh, top)

    for block in model.layers.values():
        plan = {
            # Attention(x, cos, sin, cache, layer, attn_mask): only x is a DTensor input.
            "attention": PrepareModuleInput(
                input_layouts=(seq, None, None, None, None, None),
                desired_input_layouts=(Replicate(), None, None, None, None, None),
            ),
            "attention.wq": ColwiseParallel(),
            "attention.wk": ColwiseParallel(),
            "attention.wv": ColwiseParallel(),
            "attention.wo": RowwiseParallel(output_layouts=seq),
            "feed_forward": PrepareModuleInput(input_layouts=(seq,), desired_input_layouts=(Replicate(),)),
            "feed_forward.w1": ColwiseParallel(),
            "feed_forward.w3": ColwiseParallel(),
            "feed_forward.w2": RowwiseParallel(output_layouts=seq),
        }
        if sp:
            plan["attention_norm"] = SequenceParallel()
            plan["ffn_norm"] = SequenceParallel()
        parallelize_module(block, tp_mesh, plan)


def apply_ac(model: nn.Module, mode: str) -> None:
    if mode == "none":
        return
    every = {"full": 1, "every2": 2}[mode]
    for name, block in list(model.layers.items()):
        if int(name) % every == 0:
            model.layers[name] = checkpoint_wrapper(block, preserve_rng_state=False)


def apply_fsdp(model: nn.Module, dp_mesh: DeviceMesh, pc: ParallelConfig) -> None:
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) \
        if pc.mixed_precision else MixedPrecisionPolicy()
    blocks = list(model.layers.values())
    for i, block in enumerate(blocks):
        # The last block is needed again right at the start of backward:
        # keeping it unsharded saves one all-gather per step.
        last = i == len(blocks) - 1
        fully_shard(block, mesh=dp_mesh, mp_policy=mp,
                    reshard_after_forward=pc.reshard_after_forward and not last)
    fully_shard(model, mesh=dp_mesh, mp_policy=mp, reshard_after_forward=pc.reshard_after_forward)

    if dp_mesh.device_type == "cpu":
        # FSDP2 averages gradients with ReduceOp.AVG, which NCCL supports but
        # gloo (CPU, used in tests) does not: force SUM + explicit division.
        for m in [*blocks, model]:
            m.set_force_sum_reduction_for_comms(True)

    # Explicit prefetch: issue the all-gather for the next `depth` blocks while
    # the current one computes (FSDP2 already prefetches 1 implicitly; >1
    # helps when inter-node bandwidth is the bottleneck, at some memory cost).
    if pc.prefetch_depth > 1:
        for i, block in enumerate(blocks):
            nxt = blocks[i + 1 : i + 1 + pc.prefetch_depth]
            prv = blocks[max(0, i - pc.prefetch_depth) : i][::-1]
            if nxt:
                block.set_modules_to_forward_prefetch(nxt)
            if prv:
                block.set_modules_to_backward_prefetch(prv)


def parallelize(model: nn.Module, mesh: DeviceMesh, pc: ParallelConfig) -> nn.Module:
    if pc.tp > 1:
        apply_tp(model, mesh["tp"], pc)
    apply_ac(model, pc.activation_checkpointing)
    if pc.compile:
        for name, block in list(model.layers.items()):
            model.layers[name] = torch.compile(block)
    apply_fsdp(model, mesh["dp"], pc)
    return model
