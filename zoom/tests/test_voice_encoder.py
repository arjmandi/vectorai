from types import SimpleNamespace

import numpy as np
import pytest

from experiments import voice_encode as data
from src.voice_encoder import SIZE, Chunks, normalize


def fake(raw):
    assert (raw[:, 0] == 101).all()
    active = raw != 0
    assert (raw[np.arange(len(raw)), active.sum(1) - 1] == 102).all()
    return np.column_stack(
        [np.ones(len(raw)), raw.sum(1) / 1000, (raw == 19).sum(1), np.zeros((len(raw), SIZE - 3))]
    )


def test_chunk_boundaries():
    rows = [[19] * k for k in (1, 254, 255, 508, 509, 3419)]
    chunks = Chunks.split(rows)
    a, report = chunks.packed(fake, batch=1)
    b, other = chunks.packed(fake, batch=8, limit=1536)
    assert np.array_equal(a, b) and report["pieces"] == sum(map(len, rows))
    assert other["divided"] == 4 and other["maximum"] == 3419 and report["calls"] > other["calls"]
    x = normalize(fake(np.array([[101, *([19] * 254), 102]])))
    y = normalize(fake(np.array([[101, 19, 102]])))
    np.testing.assert_array_equal(b[2], normalize(254 * x + y)[0].astype("f2"))
    with pytest.raises(ValueError):
        chunks.packed(fake, limit=128)
    with pytest.raises(ValueError):
        Chunks.split([[]])
    with pytest.raises(ValueError):
        normalize(np.zeros((1, 2)))


def test_train_only():
    for part in ("val", "test"):
        with pytest.raises(ValueError):
            data.accounts(part, "17", 2)
        with pytest.raises(ValueError):
            data.location(part, "17", "ref")
    example = SimpleNamespace(ranges=[(0, 2, True), (2, 8, False), (8, 11, True)])
    a, p = data.positions(example)
    assert a.tolist() == [0, 1, 8, 9, 10] and p.tolist() == [0, 2, 5]
    with pytest.raises(ValueError):
        data.positions(SimpleNamespace(ranges=[(0, 2, True), (1, 3, True)]))


def test_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "HOME", tmp_path)
    a = np.array([0, 5, 7], dtype="i")
    p = np.array([0, 2, 3], dtype="i")

    def encode(v):
        return Chunks.split([[19] * len(u) for u in v]).packed(fake)

    inputs = ("test", "888", "src", ["a", "b", "a b"], a, p, "version")
    record = data.store(*inputs, encode)
    assert data.store(*inputs, None) == record
    with pytest.raises(ValueError):
        data.store(*inputs[:-1], "other", None)
    with pytest.raises(ValueError):
        data.store(*inputs[:3], ["a", "b", "b a"], *inputs[4:], None)
    path = data.location(*inputs[:3])
    path.write_bytes(path.read_bytes() + b".")
    with pytest.raises(ValueError):
        data.store(*inputs, encode)
