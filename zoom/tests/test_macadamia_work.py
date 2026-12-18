import numpy as np
import pytest

from src import macadamia as m
from src.macadamia_work import TRIALS, WEIGHTS, dispatch, program, verify


def test_assignment_matches_seed_and_observed_shares_without_access_to_query():
    assert len(TRIALS) == 17
    for name in WEIGHTS:
        ids, shares = WEIGHTS[name]
        for n in (1, 17, 2048):
            x = program(name, n)
            check = program(name, n)
            assert np.array_equal(x, check) and len(x) == n
            np.testing.assert_array_less(
                np.abs(np.array([(x == k).sum() for k in ids]) - n * np.array(shares)), 1.0
            )
    assert (program("equal", 2048) == m.ONE).sum() == 1535


def test_dispatch_handles_multiple_sources_and_detects_impossible_deliveries():
    p = np.array(m.FIXED)
    n = len(p)
    loc = np.tile(np.arange(8), (n, 1))
    v = np.tile(np.array([0.85, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]), (n, 1))
    z = dispatch(p, v, v, v, loc)
    assert np.array_equal(z["level"], [0, 1, 1, 1, 2, 2, 1, 1])
    assert np.array_equal(z["needed"], [True, False, False, False, False, False, False, True])
    a = z["request"].copy()
    a[p == m.SECOND, 1] = 1
    pos = np.tile([0, 5], (n, 1))
    choice = np.where(p == m.PRODUCT, 2, 0)
    verify(p, z, a, pos, z["level"], choice)
    with pytest.raises(ValueError):
        verify(p, z, a, pos, z["level"], np.full(n, 2))
    a[p == m.SECOND, 1] = a[p == m.SECOND, 0]
    with pytest.raises(ValueError):
        verify(p, z, a, pos, z["level"], choice)


def test_selective_posterior_matches_full_computation_for_partial_batches():
    pytest.importorskip("mlx.core")
    from types import SimpleNamespace

    from src.macadamia_live import full
    from src.mint import direct
    from src.yew import Work

    class Net:
        def predict(self, ids, types):
            return np.stack((np.sin(ids * 0.31), np.cos(ids * 0.81)), axis=-1).astype("f")

    rng = np.random.default_rng(42)
    n = 67
    ptr = np.r_[0, np.cumsum([1, 38, 25, 400, 17, 33, 11, 15])]
    bank = SimpleNamespace(
        dp=ptr,
        qp=2 * np.arange(n + 1),
        word=rng.integers(30, 140, 2 * n),
        token=rng.integers(8, 270, ptr[-1]),
    )
    w = Work.make(bank, np.tile(np.arange(8), (n, 1)), np.arange(n), np.arange(n) % 8)
    select = np.resize([4, 1, 0, 1, 1, 4, 0], n)
    net = Net()
    guess, cert, padded = full(w, net, select)
    assert padded >= w.full().sum()
    assert not cert[select == 0].any()
    for i in np.flatnonzero(select):
        x = w.packet(np.array([i]))
        y = net.predict(x.ids, x.types)[0]
        v = np.concatenate([y[:1], y[x.doc[0]]])
        assert cert[i] == pytest.approx(direct(v, guess[i])[select[i]], abs=1.0e-10)
