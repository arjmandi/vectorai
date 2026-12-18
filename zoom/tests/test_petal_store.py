import numpy as np
import pytest

from src.petal_store import previous, record, response


def test_resume(tmp_path):
    f = tmp_path / "logits.npz"
    x = np.arange(100, dtype="f").reshape(5, 10, 2)
    attrs = {"sample": "train", "sha": "abc"}
    assert previous(f, attrs, x.shape) is None
    z = record(f, attrs, {"outer": 7}, x)
    assert np.array_equal(response(f, z, x.shape), x)
    assert previous(f, attrs, x.shape) == z
    with pytest.raises(ValueError):
        previous(f, {**attrs, "sample": "test"}, x.shape)
    with pytest.raises(ValueError):
        previous(f, attrs, (10, 5, 2))
    with pytest.raises(ValueError):
        record(f, attrs, {}, x)
    f.write_bytes(f.read_bytes() + b".")
    with pytest.raises(ValueError):
        response(f, z, x.shape)
