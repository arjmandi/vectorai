import numpy as np
import pytest
from scipy.special import rel_entr

from src.marginal_flow import Problem, operator


@pytest.mark.parametrize("seed", range(8))
def test_flow_dual_and_certificate(seed):
    rng = np.random.default_rng(seed)
    n = 21
    m = 7
    a = rng.integers(0, 2, (m, n))
    q = rng.random(n) + 0.01
    b = rng.random(m)
    alpha = rng.uniform(0.25, 5)
    obj = Problem(a, b, q, alpha)
    exact, _ = obj.direct()
    old = np.inf
    optimum = exact.means.argmax()
    seen = False
    for z in obj.path(500):
        p = z.probability
        assert p.sum() == pytest.approx(1.0)
        f = rel_entr(p, q / q.sum()).sum() + 0.5 * alpha * np.linalg.norm(z.means - b) ** 2
        assert f <= old + 1.0e-12
        old = f
        assert rel_entr(exact.probability, p).sum() <= z.gap + 1.0e-10
        assert (
            np.linalg.norm(exact.means - b - z.dual / alpha) <= np.sqrt(2 * z.gap / alpha) + 1.0e-7
        )
        pick, margin = obj.certificate(z, np.arange(m))
        if margin > 0:
            seen = True
            assert pick == optimum
    assert seen
    assert z.gap < 1.0e-10
    for method in ("accelerated", "local"):
        for z in obj.path(32, method):
            pick, margin = obj.certificate(z, np.arange(m))
            if margin > 0:
                assert pick == optimum


def test_identical_displays_and_missing_state():
    a, unique = operator([0, 2, 3, 4, 8, 9], 10)
    assert np.array_equal(unique, [0, 2, 3, 4])
    assert (a[:6].toarray()[:, 0] == [1, 1, 0, 0, 0, 0]).all()
    assert a[:, -1].nnz == 0
    assert a[0, :15].sum() == 15
    with pytest.raises(ValueError):
        operator([0, 9], 5)
    with pytest.raises(ValueError):
        Problem([[1]], [0], [0], 1)
    with pytest.raises(ValueError):
        Problem([[1]], [0], [1], 0)
