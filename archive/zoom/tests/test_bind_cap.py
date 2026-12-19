from itertools import product

import numpy as np
import pytest
from test_bind import enumeration, visible

from src.bind import Line, build, earned
from src.bind_cap import Layout, contained
from src.native import extension


def one_case(n, split, fee, spans, weights):
    f = build(Line.make(split, fee), spans, weights)
    layout = Layout.from_field(f, spans, weights)
    cap = list(range(n + fee * len(split) + 3))
    values = enumeration(n, split, fee, spans, weights)
    table = layout.solve(cap)
    slow = layout.solve(cap, direct=True)
    for k in ("take", "gain", "spent"):
        assert np.array_equal(getattr(table, k), getattr(slow, k))
    if len(layout.cells) < 12:
        for i in range(len(cap)):
            optimum = max((v, -c) for s, c, v in values if c <= i)
            assert (table.gain[i], -table.spent[i]) == optimum
    for alg in ("independent", "forward", "backward", "price"):
        r = layout.sequence(cap, alg)
        assert np.all(r.gain <= table.gain)
        assert np.all(np.diff(r.gain) >= 0)
        if alg != "independent":
            assert not (r.take[:-1] & ~r.take[1:]).any()
        for i, z in enumerate(r.take):
            cuts = layout.decode(z)
            s, c, v = values[sum(1 << j for j in visible(cuts))]
            assert c == r.spent[i] == f.line.price(cuts)
            assert v == r.gain[i] == earned(cuts, spans, weights)
            assert v <= table.gain[i] <= f.reveal(i)[1]
            if alg == "price":
                low, high = layout.bracket(i)
                assert np.all(z >= low) and np.all(z <= high)


@pytest.mark.parametrize("seed", range(8))
def test_direct_full_display(seed):
    rng = np.random.default_rng(692 + seed)
    for _ in range(10):
        n = int(rng.integers(1, 10))
        fee = int(rng.integers(6))
        split = sorted([j for j in range(1, n) if rng.random() < 0.17] + [n])
        all_options = [
            (a, b)
            for a in range(n)
            for b in range(a + 1, n + 1)
            if not any(a < c < b for c in split)
        ]
        spans = [all_options[j] for j in rng.integers(len(all_options), size=rng.integers(24))]
        weights = rng.integers(20, size=len(spans)).tolist()
        one_case(n, split, fee, spans, weights)


@pytest.mark.parametrize("seed", range(6))
def test_every_subset_with_obligations(seed):
    rng = np.random.default_rng(seed)
    n = 8
    for _ in range(8):
        s = np.sort(rng.integers(0, n, size=(20, 2)), axis=1)
        s[:, 1] += 1
        w = rng.integers(1, 100, size=len(s))
        field = build(Line.make([n], 0), s, w)
        layout = Layout.from_field(field, s, w)
        fixed = rng.random(len(layout.cells)) < 0.24
        upper = (rng.random(len(layout.cells)) < 0.73) | fixed
        caps = np.arange(layout.length[fixed].sum(), n + 1)
        result = layout.solve(caps, required=fixed, allowed=upper)
        choices = []
        for mask in product((False, True), repeat=len(layout.cells)):
            t = np.array(mask)
            if np.all(t >= fixed) and np.all(t <= upper):
                choices.append(
                    (layout.mass[contained(t, layout.edges)].sum(), -layout.length[t].sum())
                )
        for b, v, c in zip(caps, result.gain, result.spent, strict=True):
            assert (v, -c) == max((p, d) for p, d in choices if -d <= b)


def test_late_coordinates():
    # A huge unsupported gap changes no useful work. A huge costly cell
    # remains effectively absent under all 100 budgets.
    x = 1 << 41
    line = Line.make([3 * x], 1)
    s = [(1, 3), (2, 2 * x + 3), (2 * x + 3, 2 * x + 5), (1, 3 * x)]
    w = [1, 1000, 3, 2000]
    f = build(line, s, w)
    layout = Layout.from_field(f, s, w)
    r = layout.solve(np.arange(100))
    assert r.gain[:7].tolist() == [0, 0, 0, 3, 3, 3, 4]
    assert np.all(r.gain[6:] == 4)
    assert r.states == (len(layout.cells) + 1) * 100
    assert r.diagonals <= r.states and r.traversals <= len(s) * 100
    assert r.visits <= r.states + r.traversals
    with pytest.raises(ValueError):
        layout.solve([100, 8200])
    with pytest.raises(ValueError):
        layout.solve([1, 1])


def test_hard_trade():
    # A 50-point pair first for a 2-place display, a different singleton
    # for a one-place display. One progressive choice cannot secure both.
    s = [(0, 2), (2, 3)]
    w = [50, 24]
    f = build(Line.make([3], 0), s, w)
    layout = Layout.from_field(f, s, w)
    assert layout.sequence([1, 2], "independent").gain.tolist() == [24, 50]
    assert layout.sequence([1, 2], "forward").gain.tolist() == [24, 24]
    assert layout.sequence([1, 2], "backward").gain.tolist() == [0, 50]
    assert layout.sequence([1, 2], "price").gain.tolist() == [0, 50]


@pytest.mark.parametrize("n", [50, 127, 550])
def test_larger_budgets(n):
    rng = np.random.default_rng(3245)
    costs = rng.integers(1, 100, n)
    spans = np.sort(rng.integers(0, n, (3 * n, 2)), axis=1)
    spans[:, 1] += 1
    weights = rng.integers(1, 10**9, len(spans))
    limits = np.array([1, 200, 600, 821, 1536, 2057])
    dual = [
        extension("bind_cap").solve(costs, spans, weights, limits, opt) for opt in [True, False]
    ]
    assert all(np.array_equal(a, b) for a, b in zip(dual[0][:3], dual[1][:3], strict=True))
    for k in ([0], [-1], [8193]):
        with pytest.raises(ValueError):
            extension("bind_cap").solve(costs, spans, weights + (1 << 60), np.array(k))
