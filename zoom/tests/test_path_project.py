from itertools import product

import numpy as np
import pytest
from scipy.special import softmax

from src.passage_paths import Paths
from src.path_project import corrective, project


@pytest.mark.parametrize("seed", range(92))
def test_active_hull_certificates(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    k = 1 + seed % 4
    p = softmax(rng.normal(size=n))
    r = rng.uniform(-2, 2, (n, 7))
    q = softmax(rng.normal(size=k))
    c = rng.integers(1, 151, size=n)
    if seed % 9 == 0:
        q.fill(1.0 / k)
        c.fill(1)
        p.fill(1.0 / n)
        r.fill(0.0)
    law = Paths(p, r, q)
    z = np.array(list(product([0, 1], repeat=n)))
    values = np.array([law.prefix(np.flatnonzero(bits))[-1] for bits in z])
    costs = z @ c
    best = np.inf
    for proof, moves, peak, norm in corrective(law, c, 1e-8, 20):
        assert moves >= 0 and 1 <= peak <= n + 2
        assert norm <= best + 1e-10
        assert (z @ proof.credit + 1e-11 >= values).all()
        best = norm
        for t in np.r_[proof.rates, proof.prices, 0.0]:
            got = proof.choose(t)
            v = law.prefix(got)[-1] - t * c[got].sum()
            assert (values - t * costs).max() <= v + proof.maximum + 1e-11
    assert proof.maximum <= 1e-8


def test_collinear_projection_and_simplex():
    a = np.array([[0.9, 0.1], [0.6, 0.4], [0.6, 0.4], [0.3, 0.7]])
    x, w, n = project(a, np.array([1.0, 0.0, 0.0, 0.0]), np.ones(2))
    assert n <= len(a)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    np.testing.assert_allclose(w @ x, [0.5, 0.5], atol=1e-12)
    with pytest.raises(ValueError):
        project(a, np.array([0.0, 0.0, 0.0, 1.5]), np.ones(2))
