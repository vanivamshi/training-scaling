import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scale.model import config_from_preset
from scale.schedule import lr_at, resolve_grad_accum, scale_lr
from serve.engine import kv_bytes_per_slot, plan_kv_slots

GiB = 1 << 30


# ---- fixed global batch -------------------------------------------------------
def test_global_batch_is_constant_across_gpu_counts():
    gb, seq, mb = 1_048_576, 4096, 2
    # 8 GPUs (dp 4 x tp 2) and 32 GPUs (dp 16 x tp 2): same tokens per step.
    for dp, want in [(4, 32), (16, 8), (64, 2)]:
        accum = resolve_grad_accum(gb, mb, dp, seq)
        assert accum == want and mb * accum * dp * seq == gb


def test_global_batch_errors_are_actionable():
    with pytest.raises(ValueError, match="nearest valid"):
        resolve_grad_accum(1_000_000, 2, 4, 4096)
    with pytest.raises(ValueError, match="smaller than one micro-step"):
        resolve_grad_accum(4096, 2, 4, 4096)


# ---- learning rate -------------------------------------------------------------
def test_lr_warmup_then_cosine():
    lrs = [lr_at(s, 3e-4, 3e-5, 10, 100) for s in range(100)]
    assert lrs[0] == pytest.approx(3e-5) and lrs[9] == pytest.approx(3e-4)
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))
    assert lr_at(100, 3e-4, 3e-5, 10, 100) == pytest.approx(3e-5)


def test_lr_scales_with_batch():
    assert scale_lr(3e-4, 1 << 20, 4 << 20, "sqrt") == pytest.approx(6e-4)
    assert scale_lr(3e-4, 1 << 20, 4 << 20, "linear") == pytest.approx(1.2e-3)
    assert scale_lr(3e-4, 1 << 20, 4 << 20, "none") == pytest.approx(3e-4)


# ---- data loading -------------------------------------------------------------
def _token_file(tmp_path, n=50_000):
    import numpy as np

    p = tmp_path / "tok.bin"
    np.arange(n, dtype=np.uint32).tofile(p)
    return str(p)


def test_loader_workers_partition_data_without_duplicates(tmp_path):
    from scale.data import make_loader

    path, seq = _token_file(tmp_path), 15
    n_windows = 50_000 // (seq + 1)
    seen = []
    for dp_rank in range(2):
        ld = make_loader(path, 100, seq, 4, dp_rank, 2, "cpu", workers=2)
        for _ in range(n_windows // 2 // 4):
            x, y = next(ld)
            assert torch.equal(x[:, 1:], y[:, :-1])            # labels are inputs shifted by one
            assert (x[:, 1:] - x[:, :-1] == 1).all()            # contiguous window from the file
            seen += (x[:, 0] // (seq + 1)).tolist()
    # Within one epoch, two DP ranks x two workers never read the same window twice.
    assert len(seen) == len(set(seen))


def test_loader_records_wait(tmp_path):
    from scale.data import make_loader

    ld = make_loader(_token_file(tmp_path), 100, 15, 4, 0, 1, "cpu", workers=0)
    for _ in range(3):
        next(ld)
    assert ld.wait_s > 0


# ---- KV-cache memory check -------------------------------------------------------
def test_kv_plan():
    cfg = config_from_preset("1b", vocab_size=128_256)
    per = kv_bytes_per_slot(cfg, 640)
    assert per == 2 * 16 * 8 * 64 * 640 * 2  # K+V, layers, kv heads, head dim, tokens, bf16
    free, total = 40 * GiB, 44 * GiB
    auto = plan_kv_slots(cfg, 640, 0, free, total)
    assert 1 <= auto <= 256
    assert plan_kv_slots(cfg, 640, 32, free, total) == 32
    with pytest.raises(MemoryError, match="at most"):
        plan_kv_slots(cfg, 128_000, 64, free, total)  # 64 x 128k-token slots cannot fit
    with pytest.raises(MemoryError, match="not even one"):
        plan_kv_slots(cfg, 640, 0, 1 * GiB, total)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_engine_refuses_oversized_cache_before_allocating():
    from scale.model import Transformer
    from serve.engine import Engine

    m = Transformer(config_from_preset("tiny", vocab_size=300, max_seq_len=64, n_layers=2))
    m.init_weights(0)
    before = torch.cuda.memory_allocated()
    with pytest.raises(MemoryError):
        Engine(m, max_slots=4096, max_len=1_000_000)
    assert torch.cuda.memory_allocated() - before < 64 << 20  # failed fast, no giant allocation
