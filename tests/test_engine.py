import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scale.model import Transformer, config_from_preset
from serve.engine import Engine, Request

dev = "cuda" if torch.cuda.is_available() else "cpu"


def naive_greedy(m, prompt, n):
    toks = list(prompt)
    with torch.no_grad():
        for _ in range(n):
            logits = m(torch.tensor([toks], device=dev))
            toks.append(int(logits[0, -1].argmax()))
    return toks[len(prompt):]


def test_continuous_batching_matches_naive_decoding():
    torch.manual_seed(0)
    m = Transformer(config_from_preset("tiny", vocab_size=300, max_seq_len=128, n_layers=2))
    m.init_weights(3)
    m = m.to(dev).float().eval()
    eng = Engine(m, max_slots=3, max_len=128, device=dev, dtype=torch.float32)
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, 300, (int(n),), generator=g).tolist() for n in (5, 17, 9, 30, 2, 12)]
    lens = [7, 3, 12, 5, 9, 4]
    # More requests than slots, uneven lengths, and requests arriving mid-run:
    # exercises admission into freed slots and ragged per-slot positions.
    reqs = [eng.submit(Request(p, n)) for p, n in zip(prompts[:4], lens[:4])]
    eng.step(); eng.step()
    reqs += [eng.submit(Request(p, n)) for p, n in zip(prompts[4:], lens[4:])]
    for _ in range(200):
        if all(r.done.is_set() for r in reqs):
            break
        eng.step()
    for r, p, n in zip(reqs, prompts, lens):
        assert r.error is None
        assert r.output == naive_greedy(m, p, n)


def test_rejects_too_long():
    m = Transformer(config_from_preset("tiny", vocab_size=300, max_seq_len=64, n_layers=1))
    m.init_weights(0)
    eng = Engine(m, max_slots=1, max_len=16, device=dev, dtype=torch.float32)
    r = eng.submit(Request(list(range(10)), 10))
    assert r.done.is_set() and r.error
