import numpy as np
import pytest

from src.spine_law import Arithmetic, fit, terms


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("method", ["state", "two", "slope"])
def test_direct(seed, method):
    s = 6
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(11, seed + 1, 19))
    z[:, :, 2] = 0.4
    z[1, :, 4] = z[s, :, 4]
    obs = fit(z, s, 5, method, through_steps=True)
    ref = fit(z, s, 5, method, through_steps=False)
    assert np.isfinite(obs).all()
    np.testing.assert_allclose(obs, ref, rtol=0, atol=1e-10)
    np.testing.assert_allclose(obs[0], 0, rtol=0, atol=1e-13)
    if method == "state":
        np.testing.assert_allclose(obs[:, 1], 0, rtol=0, atol=1e-12)


def test_same_prior():
    rng = np.random.default_rng(9987)
    s, r = 6, 3
    z = rng.normal(size=(9, 300, 1))
    u = fit(z, s, r, "slope")
    x, _, cost = terms(z, s, r, "slope", 0.1)
    raw, mean, _ = terms(z, s, r, "two", 0.1)
    # Map coefficients of the earlier states to coefficients on state and velocity.
    t = np.array([[1.0, 1.0], [0, -r]])
    assert np.allclose(x[:, 0] @ t, raw[:, 0])
    y = (z[s:] - z[s])[:, :, 0].T
    k = raw[:, 0]
    coef = np.linalg.solve(k.T @ k / len(k) + t.T @ np.diag(cost[0]) @ t, k.T @ y / len(k))
    np.testing.assert_allclose(t @ coef, u[:, :2, 0].T, atol=2e-14)
    np.testing.assert_allclose(y.mean(0) - mean[0] @ coef, u[:, 2, 0], atol=2e-14)


def test_mac():
    price = Arithmetic()
    assert price.dense == 100925440 and price.pair == 8192
    assert price.write == 5242880
    full = price.charge(87, 216, 36)
    assert price.charge(87, 216, 21, tail=87) == full
    copies = price.charge(87, 216, 35)
    difference = 86 * (price.dense - price.write) + price.pair * (86 * 216 + 86 * 87 // 2)
    assert full - copies == difference
    assert price.charge(1, 216, 14) == price.charge(1, 216, 36)
    assert (
        price.charge(87, 216, 17, mode="early")
        < price.charge(87, 216, 17, mode="two_first")
        < price.charge(87, 216, 17, mode="omit")
        < price.charge(87, 216, 17, mode="state")
    )
    with pytest.raises(ValueError):
        price.charge(0, 0, 0)
