import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def test_schedule():
    from src.tally_optim import RATE, rate

    assert rate(8, 100) == RATE
    assert rate(1, 100) == RATE / 8
    assert np.isclose(rate(100, 100), RATE / 93)
    with pytest.raises(ValueError):
        rate(0, 100)
    with pytest.raises(ValueError):
        rate(101, 100)


@pytest.mark.parametrize("scale", [1.0, 16.0, 64.0])
def test_adam_reference(scale):
    from src.tally_optim import GAIN, State, rate

    rng = np.random.default_rng(907)
    q = {
        "a": rng.normal(size=(8, 4)),
        "count.bias": rng.normal(size=7),
        "endpoint.head": rng.normal(size=(9, 2)),
    }
    obj = State.initial({k: mx.array(v, mx.float32) for k, v in q.items()})
    obj.scale = scale
    a, b = {k: 0 for k in q}, {k: 0 for k in q}
    for i in range(1, 11):
        g = {k: rng.normal(size=v.shape) * (0.01 if i % 2 else 4) for k, v in q.items()}
        norm = np.sqrt(sum(np.sum(x * x) for x in g.values()))
        obj.update({k: mx.array(v * scale, mx.float32) for k, v in g.items()}, norm, 10)
        for k, t in q.items():
            r = g[k] / max(norm, 1)
            a[k] = 0.9 * a[k] + 0.1 * r
            b[k] = 0.999 * b[k] + 0.001 * r * r
            d = (a[k] / (1 - 0.9**i)) / (np.sqrt(b[k] / (1 - 0.999**i)) + 1e-8)
            q[k] = t - rate(i, 10) * (1.0 if k == "a" else GAIN) * (
                d + (0.01 * t if t.ndim > 1 else 0)
            )
            assert np.allclose(q[k], np.asarray(obj.w[k]), rtol=5e-7, atol=2e-7)
            assert np.allclose(a[k], np.asarray(obj.first[k]), rtol=4e-6, atol=2e-8)
            assert np.allclose(b[k], np.asarray(obj.second[k]), rtol=4e-6, atol=1e-9)
    with pytest.raises(ValueError):
        obj.update({}, 1, 11)
    with pytest.raises(ArithmeticError):
        obj.update({}, np.inf, 11)


def test_repeated_fit():
    from test_tally_model import fake, rows

    from src.tally_model import architecture
    from src.tally_optim import State

    spec, raw = fake()
    w, frozen = architecture({k: mx.array(v) for k, v in raw.items()}, spec)
    a = State.initial(w.copy())
    b = State.initial(w.copy())
    z = rows()
    for _ in range(2):
        v, h, n, t = a.train(frozen, [z, z], 10, spec)
        u, r, m, c = b.train(frozen, [z, z], 10, spec)
        assert np.isfinite(v) and v == u and n == m and c == t == 1
        assert h.shape == (3, 3) and np.array_equal(np.asarray(h), np.asarray(r))
    with pytest.raises(ValueError):
        a.train(frozen, [], 10, spec)
    assert a.step == b.step == 2
    for k in w:
        assert np.array_equal(np.asarray(a.w[k]), np.asarray(b.w[k]))
    assert not np.array_equal(np.asarray(a.w["count.3.weight"]), np.asarray(w["count.3.weight"]))


def test_retry_no_step_skipped(monkeypatch):
    from src.tally_optim import State

    a = State.initial({"a": mx.zeros(2)})

    def corrupt(*args):
        return 2.0, 0.0, np.inf if a.scale > 8 else 0.1, {"a": mx.ones(2)}

    monkeypatch.setattr(a, "gradient", corrupt)
    assert a.train(None, None, 10)[-1] == 4
    assert a.step == 1 and a.scale == 8
    monkeypatch.setattr(a, "gradient", lambda *args: (0.0, 0.0, np.nan, {}))
    with pytest.raises(FloatingPointError):
        a.train(None, None, 10)
    assert a.step == 1
