import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def fake(kind):
    from test_outside_data import teacher, toy
    from test_outside_field import context
    from test_tally_model import fake as small

    from src.outside_field import prepare
    from src.outside_model import Shape, architecture

    _, d = small()
    d = {k.replace("roberta.", "bert."): mx.array(v) for k, v in d.items()}
    key = "bert.embeddings.token_type_embeddings.weight"
    d[key] = mx.concatenate([d[key], -d[key]])
    shape = Shape(8, 2, (2, 3), after=1, adapter=7, eps=1e-5)
    w, frozen = architecture(d, kind, shape)
    f, take, b, mem = context()
    t, _ = teacher(toy()[0])
    data = prepare(b, mem, kind, mx.float32)
    y = tuple(map(mx.array, t.partition(take, b)))
    return w, frozen, shape, data, y


@pytest.mark.parametrize("kind", ["decay", "average", "local", "plain"])
@pytest.mark.parametrize("half", [False, True])
def test_model(kind, half):
    from src.outside_model import forward, objective
    from src.outside_optim import Trainer

    w, freeze, shape, frame, y = fake(kind)
    dtype = mx.float16 if half else mx.float32
    h, state = forward(w, freeze, frame, shape=shape, dtype=dtype)
    assert state.shape == (5, 40, 8)
    assert h[-1].shape == (5, 42, 2)
    a, mid = forward(w, freeze, frame, shape=shape, stop=2, all_exits=False, dtype=dtype)
    b, z = forward(w, freeze, frame, shape=shape, resume=mid, dtype=dtype)
    for u, v in [(a[0], h[0]), (b[0], h[1]), (z, state)]:
        np.testing.assert_array_equal(np.asarray(u), np.asarray(v))
    (loss, stats), g = mx.value_and_grad(objective)(
        w, freeze, frame, y, None, 1 / 5, shape=shape, dtype=dtype
    )
    assert np.isfinite(float(loss)) and float(loss) > 0
    assert stats.shape == (2, 3) and np.min(np.asarray(stats)) >= 0
    assert g.keys() == w.keys()
    for x in g.values():
        assert x.dtype == mx.float32 and np.isfinite(np.asarray(x)).all()
    if kind != "plain":
        assert np.max(abs(np.asarray(g["endpoint.exterior.output.weight"]))) > 0
    trainer = Trainer.initial(w.copy())
    got = trainer.advance(freeze, frame, y, 10, shape=shape, dtype=dtype)
    assert np.isfinite(got[0]) and got[-1] == 1 and trainer.step == 1
    assert not np.array_equal(
        np.asarray(trainer.w["qa_outputs.weight"]), np.asarray(w["qa_outputs.weight"])
    )
    assert all(v.dtype == mx.float32 for v in trainer.w.values())


@pytest.mark.parametrize("kind", ["decay", "average", "local", "plain"])
def test_objective(kind):
    from src.outside_model import components, objective

    w, frozen, spec, frame, y = fake(kind)

    def loss(a):
        return objective(a, frozen, frame, y, None, 1 / 5, shape=spec, dtype=mx.float32)

    _, g = mx.value_and_grad(loss)(w)
    keys = [
        "qa_outputs.weight",
        "endpoint.side.3.weight",
        "endpoint.early.2.bias",
        "encoder.layer.0.attention.self.qkv.weight",
    ]
    if kind != "plain":
        keys += ["endpoint.exterior.input.weight", "endpoint.exterior.output.weight"]
    for k in keys:
        d = np.asarray(g[k])
        u = np.zeros_like(d)
        idx = np.unravel_index(abs(d).argmax(), d.shape)
        u[idx] = 0.005
        plus = float(loss({**w, k: w[k] + mx.array(u)})[0])
        minus = float(loss({**w, k: w[k] - mx.array(u)})[0])
        np.testing.assert_allclose((plus - minus) / 0.01, d[idx], atol=5e-4, rtol=0.01)

    mask = np.array(frame[3])
    raw = np.random.default_rng(945).normal(size=y[0].shape).astype("f")
    same = raw.copy()
    same[~mask] = 10000
    a = np.asarray(components(mx.array(raw), frame[3], *y))
    np.testing.assert_array_equal(a, np.asarray(components(mx.array(same), frame[3], *y)))
    soft, hard, ok = map(np.asarray, y)
    for i, visible in enumerate(mask):
        z = raw[i, visible].astype("d")
        p = soft[i, visible].astype("d")
        logq = z / 2 - np.log(np.exp(z / 2).sum(0))
        kl = (p * (np.log(p.clip(1e-30)) - logq)).sum() / 2
        nll = np.log(np.exp(z).sum(0)).mean() - raw[i, hard[i], [0, 1]].mean()
        h = 0.35 * ok[i]
        np.testing.assert_allclose(a[i], [(1 - h) * 4 * kl + h * nll, ok[i] * nll, kl], atol=2e-6)


def test_schedule():
    from src.outside_data import Frame, Text, pointer
    from src.outside_optim import schedule

    rng = np.random.default_rng(5)
    n = 2142
    q = Text(np.arange(417), pointer([17, 80, 230, 20, 70]))
    doc = rng.integers(0, 5, n)
    f = Frame(q, q, rng.integers(0, 5, n), doc, pointer(q.lengths(doc)))

    def indices(epoch):
        a, b = zip(*schedule(f, epoch), strict=True)
        return np.concatenate(a), np.concatenate(b)

    a, b = indices(1)
    np.testing.assert_array_equal(np.sort(a), np.arange(n))
    np.testing.assert_array_equal(np.bincount(b, minlength=4) > 300, [True] * 4)
    for x, y in zip(indices(1), indices(1), strict=True):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(indices(2)[0], a)
    with pytest.raises(ValueError):
        schedule(f, 4)


def test_same_parameter_count():
    d = [fake(k)[0] for k in ("decay", "average", "local", "plain")]
    n = [sum(a.size for a in v.values()) for v in d]
    assert n[0] == n[1] > n[2] > n[3]
    for k in d[0]:
        np.testing.assert_array_equal(np.asarray(d[0][k]), np.asarray(d[1][k]))
