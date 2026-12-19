from itertools import product

import numpy as np
import pytest

from src.azalea_path import couple, grid
from src.azalea_scope import Guard
from src.bind import earned


def brute(g, caps, lo=None, hi=None):
    n = len(g.cells)
    at = np.asarray(list(product(range(4), repeat=n)), int).reshape(4**n, n)
    mask = at[:, None, :] <= np.arange(3)[None, :, None]
    allowed = (mask @ g.length <= np.asarray(caps)).all(1)
    if lo is not None:
        allowed &= ~(lo & ~mask).any((1, 2))
    if hi is not None:
        allowed &= ~(~hi & mask).any((1, 2))
    if not allowed.any():
        return None
    mask = mask[allowed]
    score = np.zeros(len(mask), "i8")
    for (a, b), mass in zip(g.edges, g.mass, strict=True):
        score += mass * mask[:, :, a:b].all(2).sum(1)
    return int(score.max())


@pytest.mark.parametrize("seed", range(47))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 8))
    spans = np.array([sorted(rng.choice(n + 1, 2, replace=False)) for _ in range(13)])
    cost = rng.integers(1, 10, len(spans))
    caps = tuple(sorted(rng.choice(n + 1, 3, replace=False)))
    layout = grid(n, spans, cost)
    optimum = brute(layout, caps)
    exact = couple(layout, caps, 10000)
    slow = couple(layout, caps, 10000, direct=True)
    part = couple(layout, caps, 0)
    assert exact.upper == exact.lower == slow.lower == slow.upper == optimum
    assert part.lower <= optimum <= part.upper
    for name, p in exact.choices.items():
        assert name == "independent" or p.monotone()
        for value, s in zip(p.gain, p.mask, strict=True):
            assert value == earned(layout.decode(s), spans, cost)
    # Force/forbid cells around a witness to keep every test feasible.
    shape = exact.choices["coupled"].mask
    lo = shape & (rng.random(shape.shape) < 0.35)
    hi = shape | (rng.random(shape.shape) > 0.3)
    v = brute(layout, caps, lo, hi)
    r = couple(layout, caps, 10000, required=lo, allowed=hi)
    assert r.lower == r.upper == v


def test_all_small_cuts():
    layout = grid(4, [[0, 1], [0, 2], [1, 3], [2, 4]], [6, 9, 10, 7])
    for caps in ((0, 1, 3), (1, 2, 3), (1, 2, 4)):
        for t in range(3):
            for i in range(len(layout.cells)):
                for value in (0, 1):
                    low = np.zeros((3, len(layout.cells)), bool)
                    high = ~low
                    (low if value else high)[t, i] = bool(value)
                    v = brute(layout, caps, low, high)
                    if v is None:
                        with pytest.raises(ValueError):
                            couple(layout, caps, required=low, allowed=high)
                    else:
                        p = couple(layout, caps, 500, required=low, allowed=high)
                        assert v == p.lower == p.upper


def test_empty():
    layout = grid(20, np.empty((0, 2), int), np.empty(0, int))
    p = couple(layout, (2, 4, 8))
    assert p.lower == p.upper == p.expanded == 0


def test_whole_negative_sentence():
    g = Guard.make("It is not a joke. I am sure.".split())
    s = [g.close(a, b) for a, b in [(0, 2), (2, 5), (3, 6), (6, 7)]]
    layout = grid(8, s, [40, 35, 3, 11])
    r = couple(layout, (2, 5, 7))
    for p in r.choices.values():
        for mask in p.mask:
            assert g.inspect(layout.decode(mask))["broken"] == 0


def test_incompatible_best():
    # The independent optimum alternates between the short and long phrase.
    p = couple(grid(5, [[0, 2], [2, 5]], [3, 6]), (2, 3, 5))
    assert p.choices["independent"].value == 18
    assert p.upper == p.lower == 15
