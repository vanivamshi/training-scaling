"""FSDP + TP must compute the same thing as one unsharded model.

Runs 4 CPU processes (gloo) as dp=2 x tp=2 with sequence and loss
parallelism, and compares loss and gradient norm with a single-process
reference on identical weights and data.
"""

import os
import socket
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scale.model import Transformer, config_from_preset
from scale.parallel import ParallelConfig, build_mesh, parallelize

SEQ, BATCH = 32, 4


def _cfg():
    return config_from_preset("tiny", vocab_size=512, max_seq_len=SEQ, n_layers=2)


def _data():
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, 512, (BATCH, SEQ + 1), generator=g)
    return x[:, :-1], x[:, 1:]


def _reference():
    torch.manual_seed(0)
    m = Transformer(_cfg())
    m.init_weights(0)
    x, y = _data()
    loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9)
    return loss.item(), gn.item()


def _worker(rank, world, port, ac, dp_size, tp_size, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.parallel import loss_parallel

    pc = ParallelConfig(dp=dp_size, tp=tp_size, mixed_precision=False, activation_checkpointing=ac)
    mesh = build_mesh(pc, "cpu")
    m = Transformer(_cfg())
    m.init_weights(0)
    parallelize(m, mesh, pc)
    x, y = _data()
    dp = mesh["dp"].get_local_rank()
    per = BATCH // dp_size
    x, y = x[dp * per : (dp + 1) * per], y[dp * per : (dp + 1) * per]
    if tp_size > 1:
        with loss_parallel():
            loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
            loss.backward()
    else:
        loss = m(x, labels=y, loss_chunk=16)  # chunked-loss path, several chunks
        loss.backward()
    lv = loss.full_tensor() if isinstance(loss, DTensor) else loss
    lv = lv.detach().clone()
    dist.all_reduce(lv)
    lv /= world  # mean over dp (tp ranks hold the same value)
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9)
    gn = gn.full_tensor() if isinstance(gn, DTensor) else gn
    if rank == 0:
        out.put((lv.item(), gn.item()))
    dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(dp, tp, ac):
    q = mp.get_context("spawn").SimpleQueue()
    mp.start_processes(_worker, args=(dp * tp, _free_port(), ac, dp, tp, q), nprocs=dp * tp, join=True,
                       start_method="spawn")
    return q.get()


@pytest.mark.parametrize("dp,tp,ac", [(2, 2, "none"), (2, 2, "full"), (4, 1, "none"), (1, 4, "none")])
def test_fsdp_tp_matches_single_process(dp, tp, ac):
    ref_loss, ref_gn = _reference()
    loss, gn = _run(dp, tp, ac)
    assert loss == pytest.approx(ref_loss, rel=1e-5)
    assert gn == pytest.approx(ref_gn, rel=1e-4)
