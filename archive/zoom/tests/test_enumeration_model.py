from itertools import product

import numpy as np
import pytest
import torch

from experiments.enumeration_fit import RATE, batches, progress
from src.enumeration import (
    Example,
    Request,
    arrange,
    canonical,
    intervals,
    normalize,
    pack,
    supervision,
)
from src.enumeration_model import equivalent, objective, partition


def test_normalized_boundary():
    x = Request(("Where",), ("Mia", ",", "the", "BAY", "bay", "an"))
    assert normalize(" The    BAY...!") == "bay"
    assert canonical(x, [(2, 4), (4, 6), (0, 1)]) == {"mia", "bay"}
    assert canonical(x, [(2, 3)]) == {""}
    assert canonical(x, []) == set()
    assert intervals((2, 2, 1, 1, 2, 0)) == ((0, 2), (2, 3), (3, 5))
    with pytest.raises(ValueError):
        intervals([0, 5])


@pytest.mark.parametrize("seed", range(30))
def test_parts(seed):
    rng = np.random.default_rng(seed)
    q = (56, 57)
    words = [
        tuple(rng.integers(10, 91, size=n)) for n in rng.integers(1, 8, size=rng.integers(1, 75))
    ]
    item = arrange(q, words, width=19, overlap=6)
    item.verify(words)
    assert max(map(len, item.pieces)) <= 19
    assert min(map(len, item.pieces)) >= len(q) + 4
    ids, shape, loc, mask = pack([item, arrange(q, words[:1], 19, 6)])
    assert mask.sum() == len(words) + 1
    assert np.all(shape[loc[0], loc[1]][mask] == 2)
    assert list(ids[loc[0], loc[1]][mask]) == [a[0] for a in words] + [words[0][0]]
    assert list(ids[loc[0], loc[2]][mask]) == [a[-1] for a in words] + [words[0][-1]]
    assert set(ids[:, 0]) == {101}


def test_gather():
    work = [(i % 24 + 2, i % 4 + 1) for i in range(63)]
    a = batches(work, 1)
    assert a == batches(work, 1) and a != batches(work, 2)
    assert sorted(i for g in a for i in g) == list(range(len(work)))
    for g in a:
        cuts = list(partition(work, g, 96))
        assert [i for h in cuts for i in h] == g
        for h in cuts:
            assert len(h) == 1 or sum(work[i][1] for i in h) * max(work[i][0] for i in h) <= 96
    assert max(progress(i, 100) for i in range(1, 101)) == RATE
    with pytest.raises(ValueError):
        progress(0, 20)
    with pytest.raises(ValueError):
        arrange([123] * 512, [(42,)])
    with pytest.raises(ValueError):
        pack([])


def legal(n):
    return [
        t
        for t in product(range(3), repeat=n)
        if not any(z == 2 and (j == 0 or t[j - 1] == 0) for j, z in enumerate(t))
    ]


@pytest.mark.parametrize("n", range(1, 6))
def test_bio(n):
    g = torch.Generator().manual_seed(7000 + n)
    logits = torch.randn((1, n, 3), generator=g, requires_grad=True)
    mask = torch.ones((1, n), dtype=torch.bool)
    x = Request(("Who",), tuple("abcde"[:n]))
    gold = legal(n)[-1]
    t, m = supervision([Example("1", x, gold)], n)
    args = torch.from_numpy(t), torch.from_numpy(m)
    y = objective("chain", logits, mask, *args)[0]
    scores = torch.stack([logits[0, range(n), list(row)].sum() for row in legal(n)])
    expected = (scores.logsumexp(0) - scores[-1]) / n
    torch.testing.assert_close(y, expected)
    a = torch.autograd.grad(y, logits)[0]
    b = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    z = objective("ends", equivalent(logits), mask, *args)[0]
    torch.testing.assert_close(z, y)
    independent = objective("bio", logits, mask, *args)[0]
    assert independent >= expected - 1e-6
    edges = equivalent(logits)[0]
    outside = logits[0, :, 0].sum()
    for t, score in zip(legal(n), scores, strict=True):
        energy = sum((edges[i, 0] + edges[j - 1, 1] for i, j in intervals(t)), outside)
        torch.testing.assert_close(energy, score)


def test_mask():
    rng = torch.Generator().manual_seed(1326)
    logits = torch.randn((2, 6, 3), generator=rng)
    mask = torch.ones((2, 6), dtype=torch.bool)
    mask[1, 3:] = False
    xs = [
        Example("a", Request(("Q",), tuple("abcdef")), (1, 0, 1, 2, 2, 0)),
        Example("b", Request(("R",), tuple("abc")), (0, 0, 0)),
    ]
    tags, mark = [torch.from_numpy(z) for z in supervision(xs, 6)]
    for name in ("ends", "chain", "bio"):
        incoming = equivalent(logits) if name == "ends" else logits
        full = objective(name, incoming, mask, tags, mark)
        own = objective(name, incoming[1:, :3], mask[1:, :3], tags[1:, :3], mark[1:, :3])
        torch.testing.assert_close(full[1], own[0])
