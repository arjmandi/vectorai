import numpy as np
import pytest

from src.address_kernel import kernel
from src.pointer import anchors
from src.ribbon import decode

pytest.importorskip("pybind11")


@pytest.mark.parametrize("seed", range(19))
def test_no_change(seed):
    rng = np.random.default_rng(seed)
    n = 48
    widths = rng.integers(1, 370, n)
    data = rng.standard_normal((n, 384, 3)).astype("f")
    if seed % 3 == 0:
        data = np.round(data * 1.5)
    z = kernel().anchors(data, widths, 30)
    for i, w in enumerate(widths):
        v = anchors(data[i : i + 1, :w, :])
        np.testing.assert_allclose(z[i], v[0], rtol=2.0e-10, atol=2.0e-10)
    read = data[:, :, :2].copy()
    regions = []
    ans = []
    for j in range(n):
        pos = rng.integers(5, 35)
        row = []
        for k in range(1 + seed % 5):
            w = rng.integers(1, 58)
            row.append((pos, pos + w, k, int(rng.integers(0, 200))))
            pos += w + 1
        regions.extend((j, *v) for v in row)
        ans.append(decode(read[j], row))
    native = kernel().decode(read, np.array(regions), 30)
    np.testing.assert_array_equal(native, np.array(ans, "f"))


def test_invalid():
    x = np.zeros((1, 5, 3), "f")
    with pytest.raises(ValueError):
        kernel().anchors(x, [6], 30)
    with pytest.raises(ValueError):
        kernel().decode(x[:, :, :2], [[0, 1, 6, 0, 3]], 30)
    with pytest.raises(ValueError):
        kernel().decode(x[:, :, :2], [[0, 1, 3, 0, 3], [0, 2, 4, 0, 3]], 30)
