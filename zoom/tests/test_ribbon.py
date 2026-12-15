import itertools

import numpy as np
import pytest

from src.ribbon import Piece, allocate, decode, encode, plan, posteriors


@pytest.mark.parametrize("seed", range(16))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    options = [
        [
            Piece(i, 0, int(k), float(z))
            for k, z in zip(rng.integers(1, 10, 3), rng.random(3), strict=True)
        ]
        for i in range(5)
    ]
    limit = 18
    all_paths = []
    for choice in itertools.product(*[[None, *r] for r in options]):
        price = sum(r.cost for r in choice if r)
        value = sum(r.mass for r in choice if r)
        if 0 < price <= limit:
            all_paths.append((price, value))
    for penalty in [0, 0.001, 0.005, 0.5]:
        selected = allocate(options, limit, penalty)
        assert len({s.rank for s in selected}) == len(selected)
        assert sum(s.cost for s in selected) <= limit
        assert sum(s.mass - penalty * s.cost for s in selected) == pytest.approx(
            max(v - penalty * p for p, v in all_paths)
        )
    r = allocate(options, limit, min_mass=0.83)
    assert sum(s.cost for s in r) == min(p for p, v in all_paths if v >= 0.83)


def test_single_interval():
    a = [Piece(1, 0, 4, 0.5), Piece(0, 3, 7, 0.2)]
    ids, seg, ranges = encode([33], [[13, 14, 15, 16, 17, 18, 19], [15, 63, 38, 7]], a)
    scores = np.zeros((len(ids), 2))
    scores[0] = 5
    scores[3, 0] = 30
    scores[11, 1] = 40
    # The best unconstrained span is the entire packed input, crossing the boundary.
    assert decode(scores, ranges)[:4] == (0, 3, 7, 40.0)
    assert decode(scores, ranges)[4] == 10.0
    assert ids[3] == 15 and not seg[2] and seg[3]


@pytest.mark.parametrize("mode", ["single", "gap", "optimal", "equal2", "equal3"])
def test_feasible(mode):
    rng = np.random.default_rng(433)
    raw = [rng.normal(size=(k, 3)) for k in (122, 31, 255, 86)]
    pieces = plan(posteriors(raw), np.array([1.0, 0.0, -0.5, -2.0]), 130, mode)
    assert sum(r.cost for r in pieces) <= 130
    assert all(0 <= a.left < a.right <= len(raw[a.rank]) for a in pieces)
    assert sum(a.mass for a in pieces) <= 1.0


def test_guards():
    with pytest.raises(ValueError):
        allocate([[Piece(0, 0, 4, 0.6)]], 4)
    with pytest.raises(ValueError):
        encode([1], [[1, 2, 3]], [Piece(1, 0, 2, 0.8)])
