from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from test_sweep import small

from src.lever import CASES, exact, issued, verify
from src.lever_search import Pricing, generate
from src.sweep import GATE, F
from src.sweep_check import scaled


def brute(t, mode, kind, mu):
    legal = t.eligible(mode)
    charge = []
    for i in range(t.n):
        row = []
        for k in range(9):
            actions = legal[i, k - 1] if k else 1
            r = [
                sum(w * int(z) for w, z in zip(mu, t.grade[i, j], strict=True))
                for j in range(9)
                if actions & (1 << j)
            ]
            row.append(k * F - max(r))
        charge.append(row)
    if kind == "opening":
        all_b = []
        for b in range(t.width):
            k = (t.cut > b).sum(1)
            all_b.append(
                min(
                    sum(row[v] for row, v in zip(charge, d, strict=True))
                    for d in product(*[(0, j) for j in k])
                )
            )
        return min(all_b)
    if kind == "stopping":
        return min(
            sum(min(row[1:]) if t.start[i, g] < a else row[0] for i, row in enumerate(charge))
            for g in range(len(GATE))
            for a in range(int(t.start[:, g].max()) + 2)
        )
    return min(
        sum(row[v] for row, v in zip(charge, d, strict=True)) for d in product(range(9), repeat=t.n)
    )


@pytest.mark.parametrize("mode,kind", CASES)
@pytest.mark.parametrize("seed", range(11))
def test_exact(seed, mode, kind):
    t = small(1001 + seed, 3)
    mu = [Fraction(seed % 7, 3), Fraction(10, 11), Fraction(seed, 7), Fraction(8, 3)]
    d, p = scaled(mu)
    truth = brute(t, mode, kind, mu)
    assert truth == Fraction(exact(t, mode, kind, d, p), d)
    model = Pricing([t], mode, kind)
    val, a = model.plan(0, mu)
    assert val == pytest.approx(float(truth / F), abs=1e-10)
    r = issued(t, mode, kind, a)
    assert (r[0] + sum(x * y for x, y in zip(r[1:], mu, strict=True))) / 100 == truth
    with pytest.raises(ValueError):
        issued(t, mode, kind, {**a, "depth": np.full(t.n, 9)})
    with pytest.raises(ValueError):
        issued(t, mode, kind, {**a, "gate": 10})
    with pytest.raises(ValueError):
        issued(t, mode, kind, {**a, "terminal": np.full(t.n, -1)})


@pytest.mark.parametrize("mode,kind", CASES)
def test_full(mode, kind):
    t = small(1510, 13)
    d = [t.n, t.n, 4, 2]
    records, log = generate([t] * 3, d, mode, kind)
    bound, support, prices = verify([t] * 3, d, records)
    assert bound["exact"] and log and support and len(prices) == 3
    records["weights"][0][0][1] = [0, 1]
    with pytest.raises(ValueError):
        verify([t] * 3, d, records)


def test_ties_and_zero():
    t = small(2591)
    t.start[:] = 0
    t.cut[:, 0] = 1
    t.cut[:, 1:] = 0
    t.verify()
    mu = [Fraction(0)] * 4
    for m, k in CASES:
        minimum, a = Pricing([t], m, k).plan(0, mu)
        assert not minimum and not issued(t, m, k, a)[0]
        assert not exact(t, m, k, 1, [0] * 4)
    bad = {**a, "opening": 1, "gate": 0, "fee": -1}
    with pytest.raises(ValueError, match="Changed opening"):
        issued(t, "keep", "stopping", bad)
    bad = {**a, "fee": 0, "depth": np.full(t.n, 2)}
    with pytest.raises(ValueError, match="Changed stopping"):
        issued(t, "keep", "opening", bad)
