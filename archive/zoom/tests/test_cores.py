import itertools

import numpy as np
import pytest

from src.cores import earned, identify, plan
from src.scope import Scope
from src.witness import chunks, feasible


@pytest.mark.parametrize("seed", range(145))
def test_lex_optimum(seed):
    rng = np.random.default_rng(5760 + seed)
    n = 2 + seed % 9
    scope = Scope(rng.random(n - 1) < 0.25, rng.random(n - 1) < 0.25)
    lens = np.diff(np.r_[0, np.flatnonzero(rng.random(n - 1) < 0.3) + 1, n])
    original = np.flatnonzero(rng.random(n) < 0.62)
    u = rng.normal(size=n)
    g = rng.normal(size=n - 1)
    width = 1 + seed % 5
    required = np.flatnonzero(rng.random(n) < 0.13)
    core = identify(lens, original, u, g, width)
    assert earned(core, original) == len(core)
    cap = int(rng.integers(1, n + 1))
    runs = int(rng.integers(1, 4))
    least = 1 + seed % 3
    target = rng.uniform(0.25, 10)
    fee = rng.random()
    choices = [[], []]
    for x in itertools.product((0, 1), repeat=n):
        if sum(x) > cap:
            continue
        take = np.flatnonzero(x)
        if set(required) - set(take) or scope.omitted(take) or not feasible(take, cap, runs, least):
            continue
        hit = sum(all(x[a:b]) for a, b in core)
        reward = u @ x + np.logical_and(x[1:], x[:-1]) @ g - fee * len(chunks(take))
        choices[0].append((hit, reward / (target + len(take))))
        choices[1].append((hit, len(set(take) & set(original))))
    for j, old in enumerate([None, original]):
        for fast in [True, False]:
            args = (scope, core, u, g, cap, runs, least, fee, target, required, old, fast)
            if not choices[j]:
                with pytest.raises(ValueError):
                    plan(*args)
            else:
                o = plan(*args)
                ans = max(choices[j])
                assert o.cores == ans[0]
                assert o.value == pytest.approx(ans[1], abs=1e-8)


def test_overlap():
    scope = Scope.from_cues([0] * 7, [7])
    h = plan(scope, [(2, 5), (3, 6)], np.ones(7), np.zeros(6), 4, 1, 1, 0.0, 1.0, fast=False)
    assert h.ids == [2, 3, 4, 5] and h.cores == 2
    assert identify([3, 4], [0, 2, 3, 4, 5, 6], [1, 1, 1, 0, 1, 2, 3], [0] * 6, 3) == [
        (0, 1),
        (4, 7),
    ]
