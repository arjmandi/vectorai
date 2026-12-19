from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from src.sweep import GATE, MODES, F, Profile, charge, groups, masks
from src.sweep_check import all_gates, prefix_min, scaled, verify
from src.sweep_search import Pricing, generate


def small(seed, n=7):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 20, (len(GATE), n))
    y[0] = 1
    y[1, :2] = 2
    g = groups(y)
    cut = charge(rng.integers(0, 8, (n, 7)) / 8)
    order = np.argsort(rng.normal(size=(n, 8)), axis=1)
    w = rng.integers(1, 5, (n, 8))
    score = rng.integers(0, 5, (n, 8))
    best, f = masks(order, score, w)
    truth = rng.integers(0, 9, n)
    hit = truth[:, None] == order
    old = rng.integers(0, 8, n)
    value = rng.integers(0, 17, (n, 9)) * (F // 16)
    h = np.column_stack((old == truth, hit)) * F
    winner = np.argmax(best[:, -1, None] == (1 << np.arange(8)), axis=1) + 1
    v = value - value[np.arange(n), winner, None]
    s = h - h[np.arange(n), winner, None]
    grade = np.stack(
        [v, s, v * (np.arange(n) < 4)[:, None], v * (np.arange(n) < 2)[:, None]], axis=-1
    )
    return Profile(g, cut, grade, best, f).verify()


def explicit(profile, mode, a, b, gate, price):
    k = profile.design(gate, a, b)
    choices = profile.eligible(mode)
    res = 0
    for i, m in enumerate(k.tolist()):
        allowed = choices[i, m - 1] if m else 1
        scores = []
        for j in range(m + 1):
            if allowed & (1 << j):
                scores.append(
                    sum(int(t) * v for t, v in zip(profile.grade[i, j], price, strict=True))
                )
        res += m * F - max(scores)
    return res


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("mode", MODES)
def test_all(seed, mode):
    t = small(seed + 39)
    model = Pricing([t], mode)
    price = [Fraction(v, 13) for v in (seed % 4, 7, 0, 81)]
    d, mu = scaled(price)
    answer, pick = model.best(0, np.array(price, float))
    for g, (low, opening) in enumerate(all_gates(t, mode, d, mu)):
        grid = [
            [explicit(t, mode, a, b, g, price) for b in range(t.width)]
            for a in range(int(t.start[:, g].max()) + 2)
        ]
        exact = min(min(k) for k in grid)
        assert Fraction(low, d) == exact == min(grid[opening])
        value, a, b = answer[g]
        assert value == pytest.approx(float(exact / F), abs=1e-10)
        assert grid[int(a)][int(b)] == exact
        m = t.design(g, int(a), int(b))
        row = t.column(mode, g, int(a), int(b), pick[np.arange(t.n), m])
        assert (row[0] + sum(v * p for v, p in zip(row[1:], price, strict=True))) / 100 == exact


@pytest.mark.parametrize("seed", range(96))
def test_scan(seed):
    rng = np.random.default_rng(seed + 4201)
    width = seed % 23 + 1
    n = 21
    data = [
        [(int(rng.integers(1, width + 1)), int(rng.integers(-15, 15)) * 10**100) for _ in range(6)]
        for i in range(n)
    ]
    batches = [list(range(i, i + 3)) for i in range(0, n, 3)]
    result = prefix_min(width, batches, data)
    current = [0] * width
    path = [0]
    for batch in batches:
        for i in batch:
            for end, delta in data[i]:
                for j in range(end):
                    current[j] += delta
        path.append(min(current))
    assert result == (min(path), path.index(min(path)))


@pytest.mark.parametrize("seed", range(8))
def test_nesting(seed):
    t = small(28 + seed)
    assert np.all(t.eligible("direct") & t.eligible("monotone") == t.eligible("direct"))
    for v in [
        replace(t, front=np.zeros_like(t.front)),
        replace(t, best=np.full_like(t.best, 7)),
        replace(t, cut=t.cut[:, ::-1]),
        replace(t, grade=t.grade.astype(float)),
    ]:
        with pytest.raises(ValueError):
            v.verify()
    with pytest.raises(ValueError):
        t.column("any", 0, 0, 0, np.ones(t.n, int))
    with pytest.raises(ValueError):
        t.design(0, 0, t.width)


@pytest.mark.parametrize("mode", MODES)
def test_primal(mode, monkeypatch):
    t = small(241)
    data = [t] * 3
    d = [t.n, t.n, 4, 2]
    proof, _ = generate(data, d, mode)
    import src.sweep_check as verifier

    monkeypatch.setattr(verifier, "PROFILES", verifier.PROFILES[:3])
    row, active, lower = verify(data, d, proof)
    assert row["exact"] and active and len(lower) == 3 * len(GATE)
    proof["weights"][0][0][1] = [0, 1]
    with pytest.raises(ValueError):
        verify(data, d, proof)
