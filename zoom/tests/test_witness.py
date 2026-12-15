from itertools import product

import numpy as np
import pytest

from src.scope import Scope
from src.witness import closure, feasible, repair


@pytest.mark.parametrize("seed", range(105))
def test_best_witness(seed):
    rng = np.random.default_rng(seed + 99)
    n = 2 + seed % 9
    scope = Scope(rng.random(n - 1) < 0.27, rng.random(n - 1) < 0.35)
    lengths = np.diff(np.r_[0, np.flatnonzero(rng.random(n - 1) < 0.3) + 1, n])
    sid = np.repeat(np.arange(len(lengths)), lengths)
    old = np.flatnonzero(rng.random(n) < 0.6).tolist()
    req = np.flatnonzero(rng.random(n) < 0.11).tolist()
    cap = int(rng.integers(0, n + 1))
    runs = int(rng.integers(1, 5))
    d = int(rng.integers(1, 4))

    def merit(z):
        shared = set(z) & set(old)
        return len(set(sid[list(shared)])), len(shared), -len(z)

    exact = None
    minimal = set(range(n))
    for arr in product([0, 1], repeat=n):
        ids = np.flatnonzero(arr).tolist()
        if scope.omitted(ids) or set(req) - set(ids):
            continue
        if set(old) <= set(ids):
            minimal.intersection_update(ids)
        if not feasible(ids, cap, runs, d):
            continue
        m = merit(ids)
        exact = max(exact, m) if exact is not None else m
    assert closure(scope, sorted(set(old) | set(req))) == sorted(minimal)
    for method in ["exact", "always"]:
        if exact is None:
            with pytest.raises(ValueError):
                repair(scope, lengths, old, cap, runs, d, req, method)
        else:
            ans, _ = repair(scope, lengths, old, cap, runs, d, req, method)
            assert merit(ans) == exact


def test_closure():
    scope = Scope.from_cues([0, 1, 0, 0, 0, 0, 1, 0], [4, 4])
    assert closure(scope, [3, 4]) == [1, 2, 3, 4, 5, 6]
    for method, expected in [("greedy", [0, 1, 2]), ("longest", [5, 6])]:
        assert repair(scope, [4, 4], [0, 2, 5, 6], 3, 2, 1, method=method)[0] == expected
    with pytest.raises(ValueError):
        repair(scope, [3, 4], [0, 2, 5, 6], 3, 2, 1)
    with pytest.raises(ValueError):
        closure(scope, [-1])
