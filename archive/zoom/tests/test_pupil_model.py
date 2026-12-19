from types import SimpleNamespace

import numpy as np
import pytest

from src.enumeration import Example
from src.pupil_data import Memory, package
from src.pupil_law import MODES

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def fake():
    from test_pupil_data import cases
    from test_tally_model import fake as small

    from src.tally_model import architecture

    shape, body = small()
    rng = np.random.default_rng(7635)
    body["roberta.embeddings.token_type_embeddings.weight"] = rng.normal(size=(2, 8)).astype("f")
    w, frozen = architecture({k: mx.array(v) for k, v in body.items()}, shape)
    rows, items = cases()
    labels = [Example(r.key, r.x, tuple([1] + [0] * (len(r.x.words) - 1))) for r in rows]
    ptr = np.cumsum([0, *[len(x.owner) for x in items]])
    scores = rng.normal(size=(ptr[-1], 2))
    t = Memory.from_scores(ptr, scores, rng.normal(size=(len(items), 4)))
    batch = package(items, labels)
    return w, frozen, shape, batch, t.select(np.arange(len(rows)), batch[6])


@pytest.mark.parametrize("kind", MODES)
def test_optimizer(kind, tmp_path, monkeypatch):
    from src import pupil_optim
    from src.pupil_optim import Fit, checkpoint, reload, restore, snapshot

    w, z, shape, batch, t = fake()
    a = Fit.initial(w.copy())
    records = [(batch, t if kind != "hard" else None, kind)]
    value, metrics, norm, attempt = a.train(z, records, 60, shape, mx.float32)
    assert metrics.shape == (3, 7) and np.isfinite(value) and norm > 0 and attempt == 1
    assert np.isfinite(np.asarray(metrics)).all()
    assert (np.asarray(metrics)[:, 3:].sum() == 0) == (kind == "hard")
    assert a.step == 1
    path = tmp_path / "test.safetensors"
    snapshot(path, a.w, kind, 1)
    view = reload(path, w, kind, 1)
    assert view["count.1.weight"].dtype == mx.float32
    assert view["embeddings.LayerNorm.bias"].dtype == mx.float16
    with pytest.raises(ValueError):
        reload(path, w, kind, 2)
    monkeypatch.setattr(pupil_optim, "disk_usage", lambda path: SimpleNamespace(free=8 * 1024**3))
    assert checkpoint(path, a, ["complete"], [kind])
    b, h = restore(path, w, [kind])
    assert h == ["complete"]
    with pytest.raises(ValueError):
        restore(path, w, [kind, "unexpected"])
    for model in (a, b):
        model.train(z, records, 60, shape, mx.float32)
    assert a.step == b.step == 2
    for name in w:
        assert np.array_equal(np.asarray(a.w[name]), np.asarray(b.w[name]))
    assert not np.array_equal(w["qa_outputs.weight"], b.w["qa_outputs.weight"])


def test_all_exits():
    from src.pupil_model import forward

    w, z, shape, batch, _ = fake()
    rows = tuple(map(mx.array, batch))

    def run(x, stop=3, **kwargs):
        return forward(w, z, x, dtype=mx.float32, shape=shape, stop=stop, **kwargs)

    y = run(rows)
    for k in (1, 2, 3):
        for a, b in zip(run(rows, k)[-1], y[k - 1], strict=True):
            assert np.array_equal(np.asarray(a), np.asarray(b))
    altered = (*rows[:7], mx.zeros_like(rows[7]), mx.zeros_like(rows[8]), rows[9])
    for a, b in zip(run(altered), y, strict=True):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(y[-1][0], run(rows, endpoints_only=True)[-1][0])
    with pytest.raises(ValueError):
        run(rows, 1, endpoints_only=True)
    with pytest.raises(ValueError):
        run(rows, 4)
    modified = run((*rows[:-1], mx.zeros_like(rows[-1])))
    assert not np.array_equal(y[-1][0], modified[-1][0])


def test_teacher_changes_gradients():
    from src.pupil_optim import Fit

    w, z, shape, batch, t = fake()
    gradients = []
    for kind in MODES:
        f = Fit.initial(w.copy())
        y = f.gradient(z, [(batch, t if kind != "hard" else None, kind)], shape, mx.float32)
        gradients.append(np.asarray(y[3]["qa_outputs.weight"]))
    assert all(not np.allclose(gradients[i], gradients[j]) for i in range(3) for j in range(i))
