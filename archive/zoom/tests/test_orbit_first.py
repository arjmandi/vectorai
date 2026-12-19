import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def setup():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_handles import Book
    from src.orbit_first import build

    mx.random.seed(398970)
    model = synthetic(64)
    rng = np.random.default_rng(42)

    def inputs(n):
        return rng.integers(0, 256, n).tolist()

    doc = Book(inputs(180), inputs(172))
    mem = build(model, doc, count=35, size=34, guard=8, tile=23)
    return model, doc, mem, [inputs(i) for i in [3, 24]]


def test_first():
    from experiments.orbit_first import summarize
    from src.folio_reader import prefill
    from src.orbit_first import evaluate

    model, doc, mem, tails = setup()
    assert len(mem) == 25
    full = prefill(model, doc.prefix, 64)[0]
    for v, w in zip(full.arrays(), mem["full"].bank.arrays(), strict=True):
        np.testing.assert_allclose(np.asarray(v), np.asarray(w), atol=1e-5)
    rows = evaluate(model, 1, mem, tails)
    stats = {r["method"]: r for r in summarize(rows)}
    assert len(stats) == len(mem)
    assert stats["full"]["response"] == stats["full"]["rate"] == 0
    assert stats["paired"]["cost"] <= stats["query"]["cost"] <= stats["fold"]["cost"]
    assert stats["paired"]["change"] > 0
    with pytest.raises(ValueError):
        summarize(rows + rows[:1])


def test_slope_and_joint():
    from src.orbit_first import effect, joint, question
    from src.orbit_fit import rotate

    model, doc, mem, tails = setup()
    q, k, v, last = question(model, tails[1], len(doc.prefix))
    for name in ("source_future_slope", "paired", "query", "fold"):
        case = mem[name]
        r = joint(case, q, k, v, last)
        dt = 0.002
        y1 = joint(case, rotate(q, dt), k, v, last)[0]
        y0 = joint(case, rotate(q, -dt), k, v, last)[0]
        np.testing.assert_allclose(np.asarray(r[1]), np.asarray((y1 - y0) / (2 * dt)), atol=6e-4)
        assert all(t.max().item() == 0 for t in effect(r, r))
        w = mx.softmax(mx.where(r[-1][None], r[2], -mx.inf), axis=-1)
        ref = w @ mx.concatenate([case.bank.value, v], axis=1)
        np.testing.assert_allclose(np.asarray(r[0]), np.asarray(ref), atol=2e-6)


def test_centered_errors():
    from src.orbit_first import effect

    scores = mx.array([[[1.0, 0.0, 99.0, 100.0], [5.0, 7.0, 6.0, 104.0]]])
    zero = mx.zeros_like(scores)
    mask = mx.array([[True, True, False, False], [True, True, True, False]])
    out = effect([zero, zero, zero, zero, mask], [zero, zero, scores, zero, mask])
    np.testing.assert_allclose(np.asarray(out[2]), [0.25 + 2.0 / 3])
