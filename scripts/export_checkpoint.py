#!/usr/bin/env python3
"""Convert a sharded training checkpoint (DCP) into one .pt file for serving.

    python scripts/export_checkpoint.py runs/ckpt exported.pt

Keeps only model weights (drops optimizer state) and strips wrapper prefixes
added by activation checkpointing and torch.compile.
"""

import sys

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

PREFIXES = ("_checkpoint_wrapped_module.", "_orig_mod.")


def main(src: str, dst: str) -> None:
    tmp = dst + ".full"
    dcp_to_torch_save(src, tmp)
    full = torch.load(tmp, map_location="cpu", weights_only=False)
    sd = {}
    for k, v in full["model"].items():
        for p in PREFIXES:
            k = k.replace(p, "")
        sd[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
    torch.save(sd, dst)
    import os

    os.remove(tmp)
    n = sum(v.numel() for v in sd.values())
    print(f"wrote {dst}: {len(sd)} tensors, {n/1e9:.2f}B params, step {int(full['step'])}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
