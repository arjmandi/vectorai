import numpy as np
import pytest
from alternate import log_normalizer, objective, values, weight
from scipy.special import logsumexp


@pytest.mark.parametrize("with_mass", (True, False))
def test_derivative(with_mass):
    rng = np.random.default_rng(1593)
    x = rng.normal(size=(124, 9))
    k = rng.normal(size=(12, 9))
    y = rng.normal(size=(124, 6))
    v = values(weight(x, k)[0], y)
    z = rng.normal(size=124) if with_mass else None
    _, jac = objective(k.ravel(), x, y, v, z)
    move = rng.normal(size=k.shape)
    eps = 1e-5
    delta = (
        objective((k + eps * move).ravel(), x, y, v, z)[0]
        - objective((k - eps * move).ravel(), x, y, v, z)[0]
    )
    assert np.isclose(delta / (2 * eps), move.ravel() @ jac, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(log_normalizer(x, k), logsumexp(x @ k.T / 3, axis=1), rtol=1e-12)
