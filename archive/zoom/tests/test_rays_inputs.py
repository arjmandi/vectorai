import numpy as np
import pytest

pytest.importorskip("torch")
from experiments.rays_encode import pad, windows  # noqa: E402


@pytest.mark.parametrize("width", [1, 2, 4, 96])
def test_identity_and_boundaries(width):
    data = [[8, 4, 7], [9], [101, 99, 110, 32, 1, 1, 7, 9, 101, 102, 0]]
    pieces, ptr = windows(data, width)
    tokens, mask, valid = pad(pieces, 101, 102, 0)
    assert valid.sum() == ptr[-1]
    result = tokens[valid].tolist()
    assert result == sum(data, [])
    for j, row in enumerate(data):
        assert result[ptr[j] : ptr[j + 1]] == row
    for j, p in enumerate(pieces):
        assert len(p) <= width and len(p) > 0
        assert tokens[j][mask[j].bool()].tolist() == [101, *p, 102]
        assert int(mask[j].sum()) == len(p) + 2
    hidden = np.array(result, dtype=np.float16)
    pooled = np.add.reduceat(hidden, ptr[:-1], dtype=np.float64) / np.diff(ptr)
    np.testing.assert_allclose(pooled, [np.mean(x) for x in data])
    with pytest.raises(ValueError):
        windows([[1], []])
