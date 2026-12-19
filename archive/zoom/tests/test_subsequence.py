import itertools
from fractions import Fraction

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.sequence_kernel import kernel

pytest.importorskip("pybind11")


def brute(sentences, costs, ref, cap, locked):
    n = len(sentences)
    best = None
    for use in itertools.product((0, 1), repeat=n):
        if (
            not all(use[i] for i in locked)
            or sum(a * b for a, b in zip(use, costs, strict=True)) > cap
        ):
            continue
        y = [x for i in range(n) if use[i] for x in sentences[i]]
        match = LCSseq.similarity(y, ref)
        score = (Fraction(match, len(y) + len(ref)), -len(y), match)
        if best is None or score > best:
            best = score
    return best[2], -best[1]


@pytest.mark.parametrize("seed", range(56))
def test_bounds(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    sentences = [rng.integers(0, 7, rng.integers(0, 13)).tolist() for _ in range(n)]
    ref = rng.integers(0, 6, rng.integers(1, 28)).tolist()
    costs = rng.integers(1, 13, n).tolist()
    locked = rng.choice(n, seed % 3, replace=False).tolist()
    cap = sum(costs[i] for i in locked) + int(rng.integers(0, 30))
    got = kernel().optimum(sentences, costs, ref, cap, locked)
    assert got[:2] == brute(sentences, costs, ref, cap, locked)
    assert got[2] >= 1
    assert kernel().optimum(sentences, costs, ref, cap)[:2] == brute(sentences, costs, ref, cap, [])


def test_errors_and_zeros():
    f = kernel().optimum
    assert f([[1, 2], [4]], [3, 1], [], 2) == (0, 0, 0)
    assert f([], [], [1], 1) == (0, 0, 0)
    assert f([[2]], [1], [1], 1, [0]) == (0, 1, 1)
    for costs, budget, anchor in [
        ([1], 0, [0]),
        ([0], 1, []),
        ([], 3, []),
        ([1], 3, [-1]),
        ([1], 2, [0, 0]),
    ]:
        with pytest.raises(ValueError):
            f([[1]], costs, [1], budget, anchor)
