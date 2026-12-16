import numpy as np
import pytest

from src.census_compact import changed, compact, counts
from src.census_positions import positions

CASES = ("equal", "rising", "perturbed", "early", "middle", "unequal")


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("n", [2, 3, 4, 8, 11, 45])
def test_defect_count(kind, n):
    s = changed(kind, n)
    a, b, c = counts(n, kind)
    assert a == positions(s, translate=False).work["leaders"]
    assert b == compact(s, defects=False).work["leaders"]
    assert c == compact(s).work["leaders"]


def check(s, seed):
    rng = np.random.default_rng(seed)
    dense = positions(s, 0.2, dense=True)
    ref = dict(zip(map(tuple, dense.spans), dense.conditional, strict=True))
    for flag in (True, False):
        fast = compact(s, 0.2, flag)
        addr = list(map(tuple, fast.spans))
        assert set(k for k, v in ref.items() if v.max() >= 0.2) <= set(addr)
        assert np.array_equal(fast.conditional, [ref[k] for k in addr])
        assert len(set(addr)) == len(addr)
        assert addr == sorted(addr, key=lambda t: (t[1] - t[0], t[0]))
        k = min(len(s) + 1, 4)
        for w in [
            *np.eye(4)[:k],
            *np.pad(rng.dirichlet(np.ones(k), size=10), ((0, 0), (0, 4 - k))),
        ]:
            p, e = fast.probabilities(w)
            q, u = dense.probabilities(w)
            assert max(p.max(initial=0), e) == pytest.approx(max(q.max(initial=0), u), abs=1e-11)
            for price in (0.2, 0.45, 1.0):
                i, j = fast.plan(w).choose(price), dense.plan(w).choose(price)
                a = p[i].sum() - len(i) * price if len(i) else e - price
                b = q[j].sum() - len(j) * price if len(j) else u - price
                assert a == pytest.approx(b, abs=1e-11)


@pytest.mark.parametrize("kind", (*CASES, "peaks", "random"))
@pytest.mark.parametrize("n", [1, 2, 7, 24, 51])
def test_field_forms(kind, n):
    check(changed(kind, n), n)


@pytest.mark.parametrize("seed", range(56))
def test_deficient_and_interrupted(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 17
    start = rng.normal(size=2) if seed % 3 == 0 else rng.integers(-2, 3, 2)
    s = start + np.arange(n)[:, None] * np.array([-0.125, 0.125])
    if seed % 2:
        for i in rng.integers(1, n, size=4):
            s[i, rng.integers(2)] -= rng.choice([0.03125, 0.125, 1.0, 2.0])
    else:
        s[n // 2 :] += rng.normal(size=s[n // 2 :].shape)
    check(s, seed)


def test_tiny_perturbation_and_error():
    s = changed("rising", 32)
    s[4, 1] = np.nextafter(s[4, 1], np.inf)
    out = compact(s)
    assert out.work["prefix"] == 4 and not out.work["certified"]
    check(s, 0)
    with pytest.raises(ValueError):
        counts(0, "early")
    with pytest.raises(ValueError):
        compact(s, 0)


@pytest.mark.parametrize("at", [2, 3, 7, 9, 10])
def test_closing_deficit_at_prefix_end(at):
    s = changed("rising", 11)
    s[at, 1] -= 1 / 512
    fast = compact(s)
    assert fast.work["prefix"] == at
    assert fast.work["band"] == at + 1
    if at + 1 < len(s):
        # At this width the prefix has strictly less weight than [1, at+1].
        assert s[0, 0] + s[at, 1] < s[1, 0] + s[at + 1, 1]
    check(s, at)
