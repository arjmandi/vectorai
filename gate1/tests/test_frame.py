import frame_code
import numpy as np
import pytest
from particles_data import compress, lift
from static import rrse


@pytest.mark.parametrize("d", [64, 384])
def test_variable_width(d):
    rng = np.random.default_rng(576)
    y = rng.normal(size=(32, d))
    code = rng.integers(32, size=100)
    wire = frame_code.encode(code, d, 128)
    np.testing.assert_array_equal(frame_code.decode(wire, y), y[code])
    with pytest.raises(ValueError):
        frame_code.decode(wire[:39] + bytes([wire[39] ^ 1]) + wire[40:], y)


def test_pythagoras():
    rng = np.random.default_rng(88)
    basis = np.linalg.qr(rng.normal(size=(18, 6)))[0]
    h = rng.normal(size=(101, 18))
    model = {"basis": basis, "scale": 0.763, "origin": rng.normal(size=18)}
    z = compress(h, model)
    fitted = z + rng.normal(size=z.shape)
    residual = rrse(h, lift(fitted, model)) ** 2 - rrse(h, lift(z, model)) ** 2
    np.testing.assert_allclose(
        residual, np.sum((z - fitted) ** 2) * model["scale"] ** 2 / np.sum(h**2)
    )
