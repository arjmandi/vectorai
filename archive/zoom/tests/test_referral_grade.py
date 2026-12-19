from itertools import combinations

import numpy as np
import pytest

from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.referral_grade import blend, edits, frontier, inspect, paired, probabilities, score


def toy():
    s = Surface.from_request(Request(("places",), ("Lima", "York", "Cork", "LIMA")))
    a, b, c, d = s.convert([(i, i + 1) for i in range(4)])
    gold = [{"lima", "york"}, {"cork"}, set(), {"york"}]
    x = [((a,), (a,), (b, d)), ((), (c,), (c,)), ((), (), (a,)), ((b,), (b,), (c,))]
    y = [((d,), (d, b), (d, b, c)), ((a,), (a,), (c, d)), ((), (c,), (c,)), ((a,), (), (a, b))]
    return inspect([s] * 4, gold, x, y)


def test_diagnostics():
    mat, changes = toy()
    n = 4
    assert mat.shape == (3, 3, n, 17)
    assert np.array_equal(mat[:, 1, :, 0], [[1, 1, 1, 1], [2, 0, 0, 0], [2, 0, 0, 1]])
    c = list(edits(changes, {"all": np.ones(n, bool)}))
    assert all(r["unstable"] == 0 for r in c if r["mode"] in ("stable", "retain"))
    assert any(r["unstable"] for r in c if r["mode"] == "raw")
    assert [r["moved"] for r in c if r["mode"] == "replace" and r["level"] == "center"] == [1]


def test_uniform_average():
    mat, _ = toy()
    a, b = mat[:2, 1]
    ids = np.ones(len(a), bool)
    two = a[:, 7] >= 2
    for k in range(5):
        w = probabilities(len(a), None, k)
        inputs = np.arange(4) + 1
        z = score(a, b, w, ids, inputs, inputs * 2, two)
        samples = []
        for p in combinations(range(4), k):
            order = np.array([*p, *sorted(set(range(4)) - set(p))])
            q = probabilities(4, order, k)
            samples.append(score(a, b, q, ids, inputs, inputs * 2, two))
        for name in (
            "paid",
            "extra_tokens",
            "multiple_paid",
            "hits",
            "returned",
            "target",
            "sets",
            "whole",
            "fixed",
            "lost",
        ):
            assert z[name] == pytest.approx(np.mean([r[name] for r in samples]))
        assert z["sets"] == pytest.approx(a[:, 5].sum() + z["fixed"] - z["lost"])


def test_conditional_interval():
    mat, _ = toy()
    a, b = mat[:2, 1, :, :3]
    u = blend(a, b, probabilities(4, None, 1))
    groups = [8, 8, 7, 9]
    rng = np.random.default_rng(349)
    diffs = []
    for _ in range(404):
        requested = rng.choice([7, 8, 9], size=3)
        idx = [i for v in requested for i, g in enumerate(groups) if v == g]

        def f(z, idx=idx):
            h, r, t = z[idx].sum(0)
            return 2 * h / (r + t)

        diffs.append(f(a) - f(u))
    rows = paired(a, {"b": b, "random": u}, groups, reps=404, seed=349, block=19)
    q = np.quantile(diffs, [0.025, 0.975, 0.0125, 0.9875])
    assert np.allclose(
        q, [rows[1][k] for k in ("low95", "high95", "low", "high")], rtol=0, atol=1e-14
    )
    assert rows[1]["passages"] == 3
    assert rows == paired(a, {"b": b, "random": u}, groups, reps=404, seed=349, block=7)
    with pytest.raises(ValueError):
        paired(a, {}, groups)
    with pytest.raises(ValueError):
        blend(a, b, np.full(4, -1))
    with pytest.raises(ValueError):
        probabilities(4, np.ones(4, int), 1)
    with pytest.raises(ValueError):
        probabilities(4, None, 5)


def test_prefix_optimality():
    mat, _ = toy()
    a, b = mat[:2, 1, :, :3].astype(int)
    info, summary, grid = frontier(a, b, {"first": np.arange(4), "last": np.arange(3, -1, -1)}, 1)
    assert info["nested"] and info["first_max"] == 1
    assert summary[0]["regret"] == 0
    assert summary[1]["regret"] > 0
    assert all(r["em_f1"] >= max(r["first"], r["last"]) for r in grid)
