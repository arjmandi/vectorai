import numpy as np
import pytest

from src.alignment import integrate, truth
from src.alignment_fit import compress, partition, reconstruct, reverse_slots


@pytest.mark.parametrize("seed", range(47))
def test_exact_loss(seed):
    r = np.random.default_rng(seed)
    y = r.integers(10, size=50)
    units = r.integers(10, size=(208, 20))
    h = truth(units, y, 16)
    basis = partition(h, bins=(4, 2, 2))
    w = r.random((len(h), len(basis)))
    w /= w.sum(1, keepdims=True)
    total = h[:, 0].sum(1)
    assert total.min() > 0
    v = reconstruct(basis, w, total, False)
    u = integrate(v)
    assert np.allclose(u[:, 0, -1], total)
    assert np.allclose(u, reconstruct(basis, w, total))
    assert np.allclose(reverse_slots(reverse_slots(u)), u)
    for mode in (False, True):
        g, b, c = compress(h, basis, mode, batch=21)
        a = ((w @ g) * w).sum(1) - 2 * (w * b).sum(1) + c
        raw = (v - h) / total[:, None, None]
        if mode:
            raw = integrate(raw, False)
        assert np.allclose((raw**2).sum((1, 2)), a, atol=1.0e-10)
