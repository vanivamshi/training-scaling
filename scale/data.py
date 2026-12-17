"""Token data for training.

Every rank in one TP group must see the *same* batch (they hold different
shards of the same model replica), so batches are indexed by the DP rank,
not the global rank.
"""

from __future__ import annotations

import numpy as np
import torch


class SyntheticTokens:
    """Random tokens: for throughput benchmarks, where data content does not matter."""

    def __init__(self, vocab: int, seq_len: int, micro_batch: int, dp_rank: int, seed: int = 0):
        self.g = torch.Generator().manual_seed(seed * 100_003 + dp_rank)
        self.shape = (micro_batch, seq_len + 1)
        self.vocab = vocab

    def __iter__(self):
        while True:
            x = torch.randint(0, self.vocab, self.shape, generator=self.g)
            yield x[:, :-1], x[:, 1:]


class MemmapTokens:
    """A flat uint16/uint32 token file, read as random windows, disjoint per DP rank."""

    def __init__(self, path: str, seq_len: int, micro_batch: int, dp_rank: int, dp_size: int,
                 dtype: str = "uint32", seed: int = 0):
        self.tokens = np.memmap(path, dtype=dtype, mode="r")
        self.win = seq_len + 1
        n = len(self.tokens) // self.win
        idx = np.random.default_rng(seed).permutation(n)
        self.idx = idx[dp_rank::dp_size]
        self.mb = micro_batch

    def __iter__(self):
        epoch = 0
        while True:
            order = np.random.default_rng(epoch).permutation(self.idx)
            for b in range(0, len(order) - self.mb + 1, self.mb):
                rows = [np.asarray(self.tokens[i * self.win : (i + 1) * self.win], dtype=np.int64)
                        for i in order[b : b + self.mb]]
                x = torch.from_numpy(np.stack(rows))
                yield x[:, :-1], x[:, 1:]
            epoch += 1


class MemmapWindows(torch.utils.data.IterableDataset):
    """MemmapTokens as a DataLoader dataset, sharded by DP rank *and* worker.

    Each worker process reads a disjoint slice of this rank's windows, so
    workers never duplicate data.
    """

    def __init__(self, path: str, seq_len: int, dp_rank: int, dp_size: int, dtype: str = "uint32",
                 seed: int = 0):
        self.path, self.dtype, self.win = path, dtype, seq_len + 1
        n = len(np.memmap(path, dtype=dtype, mode="r")) // self.win
        self.idx = np.random.default_rng(seed).permutation(n)[dp_rank::dp_size]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        tokens = np.memmap(self.path, dtype=self.dtype, mode="r")  # open per worker
        mine = self.idx[wid::nw]
        epoch = 0
        while True:
            for i in np.random.default_rng([epoch, wid]).permutation(mine):
                w = torch.from_numpy(np.asarray(tokens[i * self.win : (i + 1) * self.win], dtype=np.int64))
                yield w[:-1], w[1:]
            epoch += 1


class TimedLoader:
    """Wraps a batch iterator; moves batches to the device and records how long
    the training loop waited for data (`wait_s`), so a loader bottleneck shows
    up in the logs instead of as unexplained low MFU.

    With worker processes the batch is built in parallel with compute, and
    pinned memory makes the host-to-device copy asynchronous.
    """

    def __init__(self, it, device: str, non_blocking: bool):
        self.it, self.device, self.nb = it, device, non_blocking
        self.wait_s = 0.0

    def __iter__(self):
        return self

    def __next__(self):
        import time

        t0 = time.perf_counter()
        x, y = next(self.it)
        self.wait_s += time.perf_counter() - t0
        return x.to(self.device, non_blocking=self.nb), y.to(self.device, non_blocking=self.nb)


def make_loader(data_path: str | None, vocab: int, seq_len: int, micro_batch: int, dp_rank: int,
                dp_size: int, device: str, workers: int, seed: int = 0) -> TimedLoader:
    """Synthetic data, or a token file read either in-process (workers=0) or by
    `workers` background processes with pinned memory."""
    if data_path is None:
        return TimedLoader(iter(SyntheticTokens(vocab, seq_len, micro_batch, dp_rank, seed)), device, False)
    if workers == 0:
        return TimedLoader(iter(MemmapTokens(data_path, seq_len, micro_batch, dp_rank, dp_size, seed=seed)),
                           device, False)
    dl = torch.utils.data.DataLoader(
        MemmapWindows(data_path, seq_len, dp_rank, dp_size, seed=seed), batch_size=micro_batch,
        num_workers=workers, pin_memory=device == "cuda", prefetch_factor=4, persistent_workers=True)
    return TimedLoader(iter(dl), device, non_blocking=device == "cuda")
