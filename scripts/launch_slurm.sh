#!/bin/bash
# Multi-node launch: N nodes x 8 GPUs, one torchrun per node.
#
#   sbatch --nodes=1 scripts/launch_slurm.sh --model 8b --tp 2 --micro-batch 2 --grad-accum 4 --tag n8
#   sbatch --nodes=4 scripts/launch_slurm.sh --model 8b --tp 2 --micro-batch 2 --grad-accum 1 --tag n32
#
# Weak scaling (fixed per-GPU work) keeps micro-batch and grad-accum the same
# per GPU; strong scaling (fixed global batch) divides grad-accum by the
# node count, as in the second line (4 -> 1 when going 8 -> 32 GPUs).
#
#SBATCH --job-name=scale
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs results

HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR=$HEAD MASTER_PORT=29500

# NCCL: use InfiniBand / RoCE for inter-node, NVLink inside the node.
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-^lo,docker}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Let FSDP's all-gathers and reduce-scatters run concurrently with compute.
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun torchrun \
  --nnodes "$SLURM_NNODES" --nproc_per_node 8 \
  --rdzv_backend c10d --rdzv_endpoint "$HEAD:29500" --rdzv_id "$SLURM_JOB_ID" \
  -m scale.train "$@" --results results/bench.jsonl
