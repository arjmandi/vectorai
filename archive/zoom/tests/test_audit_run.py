from fractions import Fraction

import numpy as np
import pytest

from src.audit_order import deadlines, overlaps
from src.audit_policy import proposed, steps, strength, trace
from src.audit_run import Reader, feedback, pairs, rows, sample
from src.finite_audit import plan, prefix
from src.rank_forecast import opening


def fixture(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(3, 54))
    m = 8
    values = {
        "prior": g.integers(-2, 3, (n, m)).astype("f"),
        "head": g.integers(-3, 4, (n, m, 5)).astype("f"),
    }
    raw = g.integers(-3, 4, (n, m, 5)).astype("f")
    for key in ("lengths", "question", "lead", "initial", "last", "starts", "ends"):
        values[key] = np.arange(n)
    return g, n, m, values, raw


@pytest.mark.parametrize("seed", range(320))
def test_causal_purchases(seed):
    g, n, m, a, raw = fixture(seed)
    score = strength(a["prior"], raw)
    k = (1, 3, 7, 2)[seed % 4]
    same = bool((seed // 4) % 2)
    arc = bool((seed // 8) % 2)
    allowed = (seed // 16) % 4
    limit = min(int(g.integers(0, n)), n - 1)
    alpha = Fraction((seed % 9) + 1, 10)
    path = overlaps(score, a["head"][:, :, 2] * 2)
    if not arc:
        path = path[:, :, :1]
    first = opening(a)[:, 0]

    def ranking(v, reply):
        np.testing.assert_array_equal(reply, raw[np.arange(n), first])
        return proposed(v["prior"] + 2 * v["head"][:, :, 2] - reply[:, 2, None], first)

    order, value = ranking(a, raw[np.arange(n), first])
    step = steps(order, value, k, same)
    req = deadlines(path, step, k)

    def rng():
        return np.random.default_rng(9989123 + seed)

    def verify(execute, wanted):
        calls = np.zeros_like(wanted, "i")

        def buy(i, j):
            np.add.at(calls, (i, j), 1)
            assert not (calls > 1).any()
            return raw[i, j]

        ans = execute(buy)
        np.testing.assert_array_equal(calls, wanted)
        np.testing.assert_array_equal(ans.mask, wanted)
        np.testing.assert_array_equal(ans.choice, np.where(wanted, score, -np.inf).argmax(1))
        assert np.all(ans.paid[~wanted] == 0)
        np.testing.assert_array_equal(ans.paid[wanted], raw[wanted])
        assert sum(ans.waves) == wanted.sum()
        return ans

    qrule = plan(n, limit, min(allowed, n - 1), alpha)
    audit = sample(qrule, rng())
    cut = prefix(req.question[audit], qrule.allowed)
    x = verify(
        lambda b: rows(a, b, qrule, rng(), k, arc, first, ranking, same),
        audit[:, None] | (step <= cut),
    )
    assert x.threshold == cut and len(x.waves) <= 2
    prule = plan(n * (m - k), limit, min(allowed, n * (m - k) - 1), alpha)
    selected = np.zeros_like(step, bool)
    selected[step > 0] = sample(prule, rng())
    for mode in ("wait", "shortfall", "opening"):
        p = req.conservative if mode == "opening" else req.exact
        cut = prefix(p[selected], prule.allowed)
        x = verify(
            lambda b, mode=mode: pairs(a, b, prule, rng(), k, arc, first, ranking, mode, same),
            selected | (step <= cut),
        )
        assert x.threshold == cut
        assert len(x.waves) <= (3 if mode == "opening" else 2 + (m - k) * (prule.allowed + 1))
        if not prule.allowed:
            # At zero tolerance any required sampled item is already in the prefix.
            assert np.array_equal(np.any(req.target & ~x.mask, 1), req.question > cut)
    tr = trace(a, lambda i, j: raw[i, j], gamma=0.5, k=k)
    s = steps(tr.order, tr.offer, k, same)
    late = deadlines(path, s, k).question
    cut = prefix(late[audit], qrule.allowed)
    verify(
        lambda b: feedback(a, b, qrule, rng(), k, arc, gamma=0.5, same=same),
        audit[:, None] | (s <= cut),
    )


def test_reader_rejects_repeated_and_wrong_returns():
    _, n, _, a, raw = fixture(2)
    i = np.arange(n)
    j = opening(a)[:, 0]
    r = Reader(a, lambda i, j: raw[i, j])
    with pytest.raises(ValueError):
        r.request(np.r_[i, i], np.r_[j, j])
    r.request(i, j)
    with pytest.raises(ValueError):
        r.request(i, j)
    with pytest.raises(ValueError):
        Reader(a, lambda i, j: raw[i, j].astype("d")).request(i, j)
    with pytest.raises(ValueError):
        Reader(a, lambda i, j: raw[i, j] * np.nan).request(i, j)
