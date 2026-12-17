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
