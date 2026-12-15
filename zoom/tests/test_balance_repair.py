import numpy as np
import pytest

from src.balance import integrate
from src.balance_repair import doubling, repair
from src.coalition import Distribution


@pytest.mark.parametrize("seed", range(47))
def test_continue(seed):
    rng = np.random.default_rng(seed)
    n = 3
    x = np.exp(rng.normal(size=(n, 4, 36)))
    t = np.zeros((n, 5, 5))
    t[:, 1, 1] = 0.5
    t[:, 3, 3] = 0.5
    a = Distribution.from_components(x, t, np.full((n, 5, 4), 0.25))
    b = Distribution.from_components(x[:, :1], t, np.ones((n, 5, 1)))
    out = doubling(a, b)
    for k in np.unique(out.report["steps"]).astype(int):
        assert k > 0 and (k & (k - 1)) == 0
        ref = integrate(a, b, limit=int(k), tol=0.0)
        rows = out.report["steps"] == k
        np.testing.assert_allclose(out.delta[rows], ref.delta[rows], atol=1e-12)
    start = integrate(a, b, "unit", limit=seed % 10, tol=0.0)
    done, paid = repair(a, b, start)
    assert paid == np.count_nonzero(start.report["bound"] > 1e-5)
    assert (done.report["bound"] <= 1.0e-5).all()
    np.testing.assert_allclose(done.apply(a, b).share, b.share, atol=1.0e-9)
    np.testing.assert_allclose(done.achieved, b.share, atol=2e-7)
    assert repair(a, b, done)[1] == 0
    with pytest.raises(ValueError):
        doubling(a, b, 33)
