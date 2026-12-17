"""Global batch and learning-rate schedule.

Two rules keep training behaviour independent of the hardware layout:

1. **Fix the global batch in tokens.** Gradient accumulation is derived from
   it: grad_accum = global_batch / (micro_batch * dp * seq_len). Going from 8
   to 32 GPUs, or changing micro-batch for speed, then changes only how the
   batch is computed, never what the model is trained on.

2. **Tie the learning rate to the global batch.** If the global batch does
   change on purpose, the peak LR must change with it (square-root scaling is
   the usual rule for Adam), and the LR follows warmup then cosine decay.
"""

from __future__ import annotations

import math


def resolve_grad_accum(global_batch_tokens: int, micro_batch: int, dp: int, seq_len: int) -> int:
    per_micro_step = micro_batch * dp * seq_len
    if global_batch_tokens < per_micro_step:
        raise ValueError(f"global batch {global_batch_tokens:,} is smaller than one micro-step "
                         f"({per_micro_step:,} tokens = micro_batch {micro_batch} x dp {dp} x seq_len "
                         f"{seq_len}): lower micro_batch or use fewer data-parallel ranks (more TP)")
    if global_batch_tokens % per_micro_step:
        lo = (global_batch_tokens // per_micro_step) * per_micro_step
        hi = lo + per_micro_step
        raise ValueError(
            f"global batch {global_batch_tokens:,} tokens is not a multiple of "
            f"micro_batch {micro_batch} x dp {dp} x seq_len {seq_len} = {per_micro_step:,} tokens per "
            f"micro-step; nearest valid global batches are {lo:,} and {hi:,}")
    return global_batch_tokens // per_micro_step


def scale_lr(base_lr: float, base_batch_tokens: int, batch_tokens: int, rule: str) -> float:
    """Peak LR for a different global batch. rule: none | sqrt | linear."""
    ratio = batch_tokens / base_batch_tokens
    if rule == "none":
        return base_lr
    if rule == "sqrt":
        return base_lr * math.sqrt(ratio)
    if rule == "linear":
        return base_lr * ratio
    raise ValueError(f"unknown LR scaling rule {rule!r}")


def lr_at(step: int, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup to peak_lr, then cosine decay to min_lr at total_steps."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))
