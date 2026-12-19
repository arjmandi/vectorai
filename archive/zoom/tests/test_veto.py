from itertools import product

import numpy as np
import pytest

from src.guten_inspect import Atoms, Problem, full
from src.native import extension
from src.veto import MODES, RATIOS, Evidence, certificate, inspect, reduce


def nested(n, w):
    for y in product(*(range(n - k + 1) for k in w[::-1])):
        x = y[::-1]
        if all(x[i] >= x[i + 1] and x[i] + w[i] <= x[i + 1] + w[i + 1] for i in range(len(x) - 1)):
            yield x


def make(rng, n, widths, k=4):
    left = rng.integers(0, n, k)
    right = rng.integers(left + 1, n + 1)
    b = rng.integers(0, 7, k)
    p = Problem(left, right, b, n, widths)
    t = []
    paid = []
    for a, d, v in zip(left, right, b, strict=True):
        spans = [
            (i, j) for i in range(n) for j in range(i + 1, n + 1) if 2 * a <= i + j - 1 < 2 * d
        ]
        sub = rng.choice(len(spans), rng.integers(1, len(spans) + 2))
        u = np.asarray(spans, "i4")[sub]
        t.append(u)
        paid.append(Atoms(u, rng.multinomial(int(v), np.ones(len(u)) / len(u))))
    return Evidence.from_lists(p, t), paid


def exhaustive(problem, groups, known, rate, ref):
    def cover(s, x):
        return sum(
            a <= s[0] and s[1] <= a + w for a, w in zip(x, problem.widths.tolist(), strict=True)
        )

    def amount(x):
        return sum(
            int(v) * cover(t, x)
            for y in known.values()
            for t, v in zip(y.spans.tolist(), y.weight, strict=True)
        )

    p, q = rate or (1, 1)
    debt = q * amount(ref) if ref is not None else 0
    best = None
    for x in nested(problem.n, problem.widths.tolist()):
        cost = []
        for j, group in enumerate(groups):
            pay = [0]
            if j not in known:
                for t in group:
                    pay.append(p * cover(t, x) - (q * cover(t, ref) if ref is not None else 0))
            cost.append(max(pay) * int(problem.cap[j]))
        val = p * amount(x) - debt + sum(cost)
        if best is None or val > best[0]:
            best = (val, x, cost)
    return best


@pytest.mark.parametrize("seed", range(9))
def test_every_plan_and_possible_adversary(seed):
    rng = np.random.default_rng(seed)
    for _ in range(14):
        n = int(rng.integers(4, 11))
        w = tuple(
            sorted(
                map(int, rng.choice(np.arange(1, n + 1), size=rng.integers(1, 5), replace=False))
            )
        )
        data, paid = make(rng, n, w)
        p = data.problem
        options = [data.supports(j).tolist() for j in range(p.count)]
        service = data.new()
        paid_now = {}
        for j, t in enumerate(paid):
            if rng.random() < 0.45:
                service.reveal(j, t.spans, t.weight)
                paid_now[j] = t
        for rate in [None, (1, 1), (3, 4), (1, 3)]:
            x = None
            if rate:
                plans = list(nested(n, w))
                x = plans[int(rng.integers(len(plans)))]
            r = certificate(service, rate, x)
            value, rival, influence = exhaustive(p, options, paid_now, rate, x)
            assert (r.violation, tuple(r.rival.x), r.influence.tolist()) == (
                value,
                rival,
                influence,
            )


def test_completions_include_earlier_ties():
    p = Problem([0, 1], [1, 2], [1, 1], 2, [1])
    s = Evidence.from_lists(p, [[(0, 1)], [(1, 2)]])
    r = s.new()
    r.reveal(1, np.asarray([[1, 2]], "i4"), np.asarray([1], "i8"))
    decision = certificate(r, (1, 1))
    assert not decision.finished and decision.violation == 0 and decision.rival.x.item() == 0
    assert certificate(r, (99, 100)).finished


def test_do_not_purchase_a_score_to_prove_the_display():
    p = Problem([0, 0], [1, 1], [1, 1], 2, [1])
    s = Evidence.from_lists(p, [[(0, 1)], [(0, 1)]])
    z = s.new()
    z.reveal(0, np.asarray([[0, 1]], "i4"), np.asarray([1], "i8"))
    assert not certificate(z, None).finished and certificate(z, (1, 1)).finished
    # The earliest display is universal even before the first payment.
    assert certificate(s.new(), (1, 1)).finished


def test_mixed_coinciding_legal_intervals_at_unequal_widths():
    data = Evidence.from_lists(
        Problem([0, 1], [5, 7], [9, 10], 7, [1, 3, 6]),
        [[(3, 5), (0, 1), (0, 2), (2, 5), (3, 5)], [(1, 6), (1, 2), (2, 3), (4, 5), (6, 7)]],
    )
    for y in nested(7, [1, 3, 6]):
        d = certificate(data.new(), (1, 1), y)
        opt = exhaustive(data.problem, [data.supports(j).tolist() for j in range(2)], {}, (1, 1), y)
        assert (d.violation, tuple(d.rival.x)) == opt[:2]


def test_empty_region_makes_zero_demand():
    data = Evidence.from_lists(Problem([0], [5], [100], 5, [2, 4]), [[]])
    assert certificate(data.new(), None).finished
    assert certificate(data.new(), (1, 1)).finished


@pytest.mark.parametrize("seed", range(6))
def test_causal_calls_and_actual_quality_for_all_routes(seed):
    rng = np.random.default_rng(seed + 1000)
    for _ in range(12):
        n = 35
        widths = (4, 9, 23)
        a, paid = make(rng, n, widths, 6)
        ref = full(paid, n, widths)
        base = ()
        for mode in MODES:
            history = []

            def oracle(j, history=history, paid=paid):
                assert j not in history
                history.append(j)
                return paid[j]

            result = inspect(a, oracle, mode)
            assert tuple(history) == result.order
            if mode == "middle":
                base = result.order
            if mode.startswith("same_"):
                assert result.order == base[: len(result.order)]
            if mode in ("score", "same_score", "middle"):
                assert result.result.same(ref)
            rate = RATIOS.get(mode, (1, 1))
            p, q = rate
            if p == q:
                assert np.array_equal(ref.x, result.result.x)
            achieved = sum(t.amount(result.result.x, widths).sum() for t in paid)
            assert achieved * q >= p * ref.total
            if mode in ("address", "score", "p90"):
                test = None if mode == "score" else rate
                keep, _, _ = reduce(a, result, paid.__getitem__, test, np.ones(6))
                z = a.new()
                for j in keep:
                    z.reveal(j, paid[j].spans, paid[j].weight)
                assert certificate(z, test, result.result.x if test else None).finished


def test_unknown_commitments_are_never_available_before_payment():
    s = Evidence.from_lists(
        Problem([0, 2], [2, 4], [0, 2], 4, [1, 3]), [[(1, 2)], [(2, 3), (3, 4)]]
    )
    a = s.new()
    first = certificate(a, None)
    with pytest.raises(ValueError):
        a.reveal(1, np.array([[0, 1]], "i4"), np.ones(1, "i8"))
    with pytest.raises(ValueError):
        a.reveal(1, np.array([[3, 4]], "i4"), np.array([3], "i8"))
    assert certificate(a, None).violation == first.violation
    a.reveal(1, np.array([[3, 4]], "i4"), np.array([2], "i8"))
    with pytest.raises(ValueError):
        a.reveal(1, np.array([[3, 4]], "i4"), np.array([2], "i8"))
    for v in ([0], [2, 0], [0, 1], [0, 4], [-1, 0]):
        if v == [2, 0]:
            continue
        with pytest.raises(ValueError):
            a.judge(v, 1, 1, 1000)


def test_bad_public_inputs_and_arithmetic():
    ctor = extension("veto").Query

    def make(n=6, w=(1, 3), s=((0, 2),), i=(0, 1), c=(5,)):
        return ctor(n, np.array(w, "i4"), np.array(s, "i4"), np.array(i, "i4"), np.array(c, "i8"))

    for kw in [
        dict(w=[1, 1]),
        dict(w=[0]),
        dict(n=2),
        dict(s=[[0, 0]]),
        dict(i=[0, 5]),
        dict(c=[1 << 60]),
        dict(c=[-1]),
    ]:
        with pytest.raises(ValueError):
            make(**kw)
    obj = make()
    for r in [(0, 1), (1, 0), (2, 1), (1, 1001)]:
        with pytest.raises(ValueError):
            obj.judge([0, 0], *r, 100)
