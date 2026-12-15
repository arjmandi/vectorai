from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from src.compass import Packet, Plan, Reader, Shared, unit
from src.water import LIST, SHIFTS, Posts, Study, compare, water


@pytest.mark.parametrize("n", [1, 2, 5, 21, 128])
def test_continuous_optimum(n):
    rng = np.random.default_rng(42)
    w = rng.uniform(size=n)
    w /= w.sum()
    x = np.exp(rng.normal(size=(n, 37)))
    total = w @ x
    floor = x * rng.uniform(size=x.shape)
    floor[:, 0] = 0
    floor[:, 1] = x[:, 1]
    result = water(total, floor, w)
    expected = []
    for i, s in enumerate(floor.T):

        def error(level, minimum=s, amount=total[i]):
            return w @ np.maximum(minimum, level) - amount

        z = 0.0 if error(0) > -1e-14 else brentq(error, 0, total[i] * 1.001, xtol=1e-14)
        expected.append(w @ np.log(np.maximum(s, z)))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    assert np.all(w @ np.log(x) <= result + 1e-12)
    assert np.all(result <= np.log(total) + 1e-12)
    np.testing.assert_allclose(water(total, x, w), w @ np.log(x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(water(total, np.zeros_like(x), w), np.log(total))


def test_invalid():
    x = np.ones((3, 4))
    w = np.ones(3) / 3
    with pytest.raises(ValueError):
        water(np.zeros(4), x, w)
    with pytest.raises(ValueError):
        water(np.ones(4), 2 * x, w)
    with pytest.raises(ValueError):
        water(np.ones(4), x, 2 * w)
    with pytest.raises(ArithmeticError):
        compare(np.ones(9), np.arange(9), 8)
    with pytest.raises(ValueError):
        compare(np.ones(9), np.arange(9), 10)


def test_ties_and_stop():
    rng = np.random.default_rng(8)
    for k in (1, 3, 8):
        for _ in range(24):
            y = rng.integers(10, size=95)
            u = y + rng.integers(6, size=95)
            keep, _, cut = compare(u, y, k, extra=0)
            seen = []
            for j in np.argsort(-u, kind="stable"):
                if len(seen) >= k and u[j] < sorted(y[seen])[-k]:
                    break
                seen.append(j)
            np.testing.assert_array_equal(sorted(seen), np.flatnonzero(keep))
            assert cut == sorted(y)[-k]


@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_full_trace(bits):
    rng = np.random.default_rng(56)
    s = Shared(
        unit(rng.normal(size=(139, 16))).astype("<f2"),
        np.eye(16, dtype="<f4"),
        np.eye(16, dtype="<f4"),
    )
    ptr = np.r_[0, np.cumsum(rng.integers(1, 100, size=35))]
    codes = rng.integers(len(s.table), size=ptr[-1], dtype="u2")
    plan = Plan.make(codes, ptr, len(s.table), s.digest(), 16, True)
    p = Packet.read(
        plan.write(
            "tilt", bits, rng.normal(size=(35, 16)), rng.normal(size=35), rng.uniform(0, 2, size=35)
        ),
        s,
    )
    q = rng.normal(size=(10, 16))
    ids = rng.integers(139, size=len(q), dtype="u2")
    score = Reader(s, p).score(q, ids, np.array([0, len(q)]))[0]
    rows = Study(s, p).audit(q, ids, score, 8)
    assert len(rows) == len(SHIFTS) * len(LIST)
    for r in rows:
        assert r["growth"] <= 1e-13 and r["breach"] <= 1e-13
        assert r["revisit"] >= 8 and r["direct_error"] <= 1e-13
        if r["limit"] == 256:
            assert r["revisit"] == 8 and r["same"] == 1 and abs(r["slack"]) < 1e-12
            assert r["postings"] == r["full"]
        if not r["limit"]:
            assert not r["postings"]
    with pytest.raises(ValueError):
        Posts.from_packet(replace(p, mode="max"))
    with pytest.raises(ArithmeticError):
        Study(s, p).audit(q, ids, score + 1, 8)
