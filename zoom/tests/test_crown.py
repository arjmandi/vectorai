import numpy as np
import pytest

from experiments.crown_integer import random_cases, verify_case
from src.census_positions import positions
from src.chord import field
from src.crown import exact, solve


def verify_against_full(s, priors=None, floor=0.2):
    ref = positions(s, floor, dense=True)
    records = {tuple(span): row for span, row in zip(ref.spans, ref.conditional, strict=True)}
    out = solve(s, priors, floor)
    high = out.data
    assert np.array_equal(high["logz"], ref.logz)
    keys = [tuple(span) for span in high["spans"]]
    assert set(keys) >= {k for k, p in records.items() if p.max() >= floor}
    assert sorted(set(keys), key=lambda q: (q[1] - q[0], q[0])) == keys
    for a, v in zip(keys, high["conditional"], strict=True):
        assert np.array_equal(records[a], v)
    for k, item in enumerate(out.winners):
        w = item["prior"]
        if k == 0:
            assert np.allclose(w, ref.mixture())
        p, e = ref.probabilities(w)
        addr = item["i"], item["stop"]
        assert np.array_equal(item["conditional"], records[addr])
        assert abs(item["score"] - p.max()) < 1.0e-10
        assert abs(item["posterior"] - p.max()) < 1.0e-10
        assert abs(item.get("direct", p.max()) - p.max()) < 1.0e-10
        assert item["violations"] == 0
        assert item["pairs"] <= len(s) * (1 + int(np.ceil(np.log2(len(s)))))
        for skip in (True, False):
            fast = out.panel(k, skip)
            q, f = fast.probabilities(w)
            assert max(q.max(initial=0), f) == pytest.approx(max(p.max(), e), abs=1e-10)
            for price in (floor, 0.9 * floor + 0.1, 1.0):
                ii = ref.plan(w).choose(price)
                jj = fast.plan(w).choose(price)
                val = p[ii].sum() - len(ii) * price if len(ii) else e - price
                refval = q[jj].sum() - len(jj) * price if len(jj) else f - price
                assert val == pytest.approx(refval, abs=1e-10)


@pytest.mark.parametrize(
    "kind",
    ("equal", "peaks", "random", "rising", "perturbed", "early", "middle", "unequal", "concave"),
)
@pytest.mark.parametrize("n", (1, 2, 3, 7, 9, 16, 24, 64))
def test_structure(kind, n):
    verify_against_full(field(kind, n))


@pytest.mark.parametrize("seed", range(140))
def test_scores(seed):
    n = 3 + seed % 26
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, 2)) * (0.001, 0.25, 1.0, 4.0, 17.0, 50.0)[seed % 6]
    if seed % 9 == 0:
        scores = rng.integers(-4, 5, size=(n, 2)).astype(float)
    v = rng.dirichlet(np.ones(4), size=4)
    if seed % 2:
        # Tilt by Z so that the same index can win at widely separated ends.
        z = positions(scores, dense=True).logz
        v *= np.exp(z - z.max())
        v /= v.sum(1, keepdims=True)
    verify_against_full(scores, np.vstack((np.eye(4), v)), (0.01, 0.20, 0.63, 1.0)[seed % 4])


def test_integer_branches():
    hits = [verify_case(*a) for a in random_cases(size=200)]
    assert sum(q["splits"] for q in hits) > 1
    assert sum(q["two"] for q in hits) > 1
    assert verify_case([1] * 9, [1] * 9, [1, 0, 0])["tied"]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 32, 64, 256])
def test_uniform_weights(n):
    x = solve(np.zeros((n, 2)), keep=False)
    assert "spans" not in x.data and "conditional" not in x.data
    m = x.winners[1]
    assert m["i"] == 0 and m["stop"] == 1
    assert abs(m["posterior"] - 2 / (n * (n + 1))) < 1.0e-12
    if n & (n - 1) == 0:
        assert m["pairs"] == n + n * int(np.log2(n)) // 2


def test_rejected_calls():
    for s, w in [
        (np.zeros((1, 2)), [[0, 0, 1, 0]]),
        (np.zeros((7, 2)), [[0, 0, 1.2, -0.2]]),
        (np.zeros((4, 2)), [[0, 0.3, 0.2, 0]]),
        (np.zeros((4, 2)), [[0, 0.3, 0.2, 0.4, 0.1]]),
        (np.zeros((4, 3)), [[1, 0, 0, 0]]),
    ]:
        with pytest.raises(ValueError):
            solve(s, w)
    with pytest.raises(ValueError):
        solve(np.zeros((3, 2)), minimum=0)
    with pytest.raises(ValueError):
        exact([[1, -1, 0]], [[1, 0, 0]], np.zeros((0, 2), "i"))
    with pytest.raises(ValueError):
        exact([[1, 1 << 60, 0]], [[1, 0, 0]], np.zeros((0, 2), "i"))
