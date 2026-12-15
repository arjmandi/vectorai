from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse

from src.native import extension
from src.water_live import ERROR, MODES, apportion, make_index


def test_log_reduction_and_constant():
    # log 2 = 2 atanh(1/3).
    series = sum(2 * Fraction(1, 3) ** i / i for i in range(1, 32, 2))
    radius = Fraction(2, 33) * Fraction(1, 3) ** 33 * Fraction(9, 8)
    literal = Fraction.from_float(float.fromhex("0x1.62e42fefa39efp-1"))
    assert max(abs(series - literal), abs(series + radius - literal)) < Fraction(1, 10**15)
    f = extension("water").logarithm
    x = np.exp2(np.linspace(-99, 99, 32001))
    x = np.r_[x, np.ldexp(np.full(199, 1.5), np.arange(-99, 100))]
    assert np.abs(np.array(list(map(f, x))) - np.log(x)).max() < 3e-13
    with pytest.raises(ValueError):
        f(0.0)


def test_weights():
    w = apportion([1, 1, 1])
    assert w[0] > w[1] == w[2]
    assert sum(map(Fraction.from_float, w)) == 1
    for bad in ([1, 0], [1e-40, 0.1], [1] * 257, [np.nan], []):
        with pytest.raises(ValueError):
            apportion(bad)


@pytest.mark.parametrize("q", [1, 3, 5, 37, 256])
@pytest.mark.parametrize("types", [1, 2, 4, 17, 143])
def test_floor_bound(q, types):
    r = np.random.default_rng(42 + q + types)
    n = 67
    counts = r.integers(0, 6, (n, types))
    counts[:, 0] += 1
    index = make_index(sparse.csr_matrix(counts))
    w = apportion(r.uniform(1, 100, q))
    K = np.exp2(r.uniform(-48, 48, size=(q, types)))
    a = r.uniform(-64, 64, n)
    b = r.uniform(0, 1, n)
    b[0] = 0
    args = (K, w, a, b)
    direct = index.all(*args)
    mathematical = a + b * (np.log(counts @ K.T / counts.sum(1)[:, None]) @ w)
    assert np.abs(direct - mathematical).max() < ERROR
    assert index.bytes() > 0
    for k in (1, 8, n):
        target = np.argsort(-direct, kind="stable")[:k]
        for mode in (-1, *MODES):
            x = index.search(*args, k, mode, True)
            np.testing.assert_array_equal(x["ids"], target)
            np.testing.assert_array_equal(x["values"], direct[target])
            y = index.search(*args, k, mode, False)
            np.testing.assert_array_equal(x["ids"], y["ids"])
            assert x["opened"] == y["opened"]
            assert y["bounds"].size == y["visits"].size == 0
            if mode != -1:
                assert np.all(x["bounds"] >= direct)
                assert np.all(x["bounds"] >= mathematical)
                np.testing.assert_array_equal(
                    np.sort(x["visits"]),
                    np.flatnonzero(x["bounds"] >= direct[target[-1]] - 2 * ERROR),
                )


def test_decimal_extremes():
    # Almost all mass on one forced floor. A valid enclosure cannot lose the
    # last word to catastrophic cancellation. The residual is allowed slack.
    counts = np.array([[65534, 1], [1, 65534], [2, 1], [3, 3], [300, 6]])
    K = np.array([[2.0**48, 2.0**-48], [2.0**-48, 2.0**-48]])
    index = make_index(sparse.csr_matrix(counts))
    w = np.array([1 - 2.0**-40, 2.0**-40])
    a = np.array([64.0, -64, 0, 10, 0])
    b = np.ones(5)
    score = index.all(K, w, a, b)
    bounds = index.search(K, w, a, b, 2, 4, True)["bounds"]
    with localcontext() as ctx:
        ctx.prec = 70
        for g, row in enumerate(counts.tolist()):
            truth = D(a[g])
            for t, values in enumerate(K):
                part = sum(u * D(v) for u, v in zip(row, values, strict=True))
                truth += D(w[t]) * (part / sum(row)).ln()
            assert abs(truth - D(score[g])) < D(ERROR)
            assert truth <= D(bounds[g])


def test_largest_row():
    index = make_index(sparse.csr_matrix(np.ones((1, 65535))))
    K = np.exp2(np.linspace(-48, 48, num=65535))[None, :]
    w = np.array([1.0])
    a, b = np.array([0.0]), np.array([1.0])
    y = index.search(K, w, a, b, 1, 4, True)
    assert y["values"][0] <= y["bounds"][0]
    assert y["pairs"] == 65535


def test_ties():
    x = make_index(sparse.eye(32, format="csr"))
    K = np.ones((2, 32))
    y = x.search(K, np.full(2, 0.5), np.zeros(32), np.zeros(32), 8, 4, True)
    assert not y["order"] and not y["set"]
    assert y["opened"] == 32
    assert y["postings"] == 8
    np.testing.assert_array_equal(y["ids"], np.arange(8))
    np.testing.assert_array_equal(y["visits"], np.arange(32))


def test_rejections():
    m = extension("water")

    def arr(v):
        return np.array(v, dtype=np.int32)

    for p, code, count in (
        ([0, 2], [0, 1], [65535, 1]),
        ([0, 2], [1, 1], [1, 1]),
        ([0, 1], [0], [0]),
        ([0, 2, 1], [0], [1]),
        ([0, 1], [2], [1]),
    ):
        with pytest.raises(ValueError):
            m.Index(arr(p), arr(code), arr(count), 2)
    x = make_index(sparse.eye(2, format="csr"))
    for j, v in ((0, np.nan), (0, 0.0), (0, 2.0**49), (1, 0.3), (2, 65.0), (3, -0.5)):
        args = [np.ones((2, 2)), np.full(2, 0.5), np.zeros(2), np.ones(2)]
        args[j].flat[0] = v
        with pytest.raises(ValueError):
            x.all(*args)
