from types import SimpleNamespace

import numpy as np
import pytest

from src import tally_io as io
from src.enumeration import Example, Request, arrange


def examples():
    items = []
    inputs = []
    for n in (13, 3, 7):
        x = Request(("q",), tuple("a" for _ in range(n)))
        items.append(Example(str(n), x, ()))
        inputs.append(arrange([21, 2], [[6 + i] for i in range(n)], 16, 4))
    return items, inputs


def test_observation(tmp_path):
    data, _ = examples()
    x = np.arange(138).reshape(3, 23, 2)
    h = np.arange(36).reshape(3, 3, 4)
    ptr = np.array([0, 13, 16, 23])
    p = tmp_path / "a.npz"
    checksum = io.store(p, data, io.identity(data), "model", ptr, x, h)
    got = io.load(p, data, "model", checksum)
    for k, (a, b) in enumerate(got):
        assert np.array_equal(a, x[:, ptr[k] : ptr[k + 1]])
        assert np.array_equal(b, h[:, k, :])
    with pytest.raises(ValueError):
        io.load(p, data, "model_2", checksum)
    with pytest.raises(ValueError):
        io.load(p, data[::-1], "model", checksum)
    with pytest.raises(ValueError):
        io.load(p, data, "model", "wrong")
    with pytest.raises(ValueError):
        io.store(p, data, "wrong", "m", ptr, x, h)
    with pytest.raises(ValueError):
        io.store(p, data, io.identity(data), "m", ptr, x[:1], h)
    with pytest.raises(ArithmeticError):
        io.store(p, data, io.identity(data), "m", np.array([0, 13, 15, 23]), x, h)
    for n in (0, -1, 5):
        with pytest.raises(ValueError):
            io.predictions("valid", n)
        with pytest.raises(ValueError):
            io.weights(n)
    with pytest.raises(ValueError):
        io.predictions("train", 2)


@pytest.fixture()
def cpu():
    mx = pytest.importorskip("mlx.core")
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield mx
    mx.set_default_device(prior)


def test_device_snapshot(monkeypatch, tmp_path, cpu):
    from test_tally_model import fake, rows

    from src.tally_model import architecture
    from src.tally_optim import State

    mx = cpu
    shape, raw = fake()
    w, frozen = architecture({k: mx.array(v) for k, v in raw.items()}, shape)
    state = State.initial(w.copy())
    state.train(frozen, [rows()], 10, shape)
    p = tmp_path / "resume.safetensors"
    monkeypatch.setattr(io, "disk_usage", lambda k: SimpleNamespace(free=0))
    assert not io.resume_store(p, state, ["one"], "identity") and not p.exists()
    monkeypatch.setattr(io, "disk_usage", lambda k: SimpleNamespace(free=5 * 1024**3))
    assert io.resume_store(p, state, ["one"], "identity")
    a, b = io.resume_load(p, w, "identity")
    with pytest.raises(ValueError):
        io.resume_load(p, w, "other")
    assert a.step == 1 and a.scale == state.scale and b == ["one"]
    a.train(frozen, [rows()], 10, shape)
    state.train(frozen, [rows()], 10, shape)
    for k in w:
        assert np.array_equal(np.asarray(state.w[k]), np.asarray(a.w[k]))
    path = tmp_path / "snapshot.safetensors"
    io.snapshot(path, a.w)
    restored = io.reload(path, w)
    for k, v in restored.items():
        assert np.array_equal(np.asarray(v), np.asarray(state.w[k].astype(v.dtype)))
    with pytest.raises(ValueError):
        io.reload(path, {})


def test_output_order(cpu, monkeypatch):
    from test_tally_model import fake

    from src import tally_model as mod
    from src.tally_data import batch

    mx = cpu
    shape, raw = fake()
    w, frozen = mod.architecture({k: mx.array(v) for k, v in raw.items()}, shape)
    original = mod.forward
    monkeypatch.setattr(
        mod, "forward", lambda *a, **kw: original(*a, **kw, shape=shape, dtype=mx.float32)
    )
    monkeypatch.setattr(io, "STAGES", shape.stages)
    data, inputs = examples()
    for stop in (1, 2, 3):
        ptr, s, h, padded = io.infer(w, frozen, inputs, limit=32, stop=stop)
        assert np.array_equal(np.diff(ptr), [len(r.x.words) for r in data])
        assert padded == 64
        full = mod.forward(w, frozen, mod.arrays(batch(inputs)), stop=stop)
        for k, (x, z) in enumerate(full):
            assert np.allclose(np.asarray(z), h[k], atol=2e-6)
            for i, r in enumerate(data):
                assert np.allclose(
                    np.asarray(x)[i, : len(r.x.words)], s[k, ptr[i] : ptr[i + 1]], atol=2e-6
                )
