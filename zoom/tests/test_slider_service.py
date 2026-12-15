from fractions import Fraction

import numpy as np
import pytest

from src.audit_policy import steps, strength, trace
from src.finite_audit import prefix
from src.slider_band import Band, menu
from src.slider_service import PaidSlider


@pytest.mark.parametrize("seed", range(218))
def test_arbitrary_order_no_duplicate_or_lookahead(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(4, 85))
    m = 8
    a = {
        "prior": g.integers(-2, 3, (n, m)).astype("f"),
        "head": g.integers(-3, 4, (n, m, 5)).astype("f"),
    }
    for key in ("lengths", "question", "lead", "initial", "last", "starts", "ends"):
        a[key] = np.arange(n)
    raw = g.integers(-3, 4, (n, m, 5)).astype("f")
    if seed % 13 == 0:
        raw[:] = 0
        a["prior"][:] = 0
    gamma = (0, 0.5, 1, 2)[seed % 4]
    band = menu(n, lo=n // 15, hi=n // 2, alpha=Fraction(1, 4))["exact"]
    if seed % 9 == 0:
        band = Band(n, n, ())
    count = np.zeros((n, m), int)

    def pay(i, j):
        np.add.at(count, (i, j), 1)
        assert count.max() == 1
        return raw[i, j]

    ctrl = PaidSlider(a, pay, band, g, gamma=gamma)
    survey = ctrl.inspected
    truth = strength(a["prior"], raw)
    all_path = trace(a, lambda i, j: raw[i, j], gamma=gamma)
    rank = steps(all_path.order, all_path.offer, 1)
    idx = np.arange(n)
    last = rank[idx, truth.argmax(1)]
    wanted = np.zeros((n, m), bool)
    for r in list(g.permutation(band.limits)) + [n, 0, n // 4, n // 2, 0]:
        view = ctrl.view(int(r))
        d = band.exceptions(int(r))
        q = rank.max() if d < 0 else prefix(last[survey], d)
        mask = survey[:, None] | (rank <= q)
        wanted |= mask
        assert np.array_equal(mask, view.mask)
        assert np.array_equal(count, wanted)
        assert view.acquired == int(wanted.sum()) == sum(ctrl.reader.waves)
        assert np.array_equal(view.choice, np.where(mask, truth, -np.inf).argmax(1))
        assert view.bound <= r
    with pytest.raises(ValueError):
        ctrl.view(-1)
