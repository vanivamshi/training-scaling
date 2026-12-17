"""FLOP accounting for MFU (model FLOPs utilisation).

MFU = achieved model FLOPs per second / peak hardware FLOPs per second.

Model FLOPs per token for training (forward + backward), PaLM convention:
    6 * N  +  12 * n_layers * dim * seq_len
N = parameters excluding the input embedding (the embedding is a lookup, the
output projection is a real matmul). The second term is attention's QK^T and
AV matmuls. Recomputation from activation checkpointing is *not* counted:
that is what makes it MFU and not HFU (hardware FLOPs utilisation).
"""

from __future__ import annotations

# Dense bf16 tensor-core peak, TFLOPS (no sparsity).
PEAK_TFLOPS = {
    "A40": 149.7,
    "A100": 312.0,
    "H100 SXM": 989.0,
    "H100 PCIe": 756.0,
    "H200": 989.0,
    "L40S": 362.0,
    "A10G": 70.0,  # approximate; AWS g5
}


def peak_tflops_for(device_name: str) -> float:
    name = device_name.upper()
    if "H100" in name:
        return PEAK_TFLOPS["H100 PCIe" if "PCIE" in name else "H100 SXM"]
    for key, v in PEAK_TFLOPS.items():
        if key.split()[0] in name:
            return v
    raise KeyError(f"unknown GPU {device_name!r}: pass --peak-tflops")


def train_flops_per_token(n_params_no_embed: int, n_layers: int, dim: int, seq_len: int) -> float:
    return 6.0 * n_params_no_embed + 12.0 * n_layers * dim * seq_len


def mfu(tokens_per_sec_per_gpu: float, flops_per_token: float, peak_tflops: float) -> float:
    return tokens_per_sec_per_gpu * flops_per_token / (peak_tflops * 1e12)
