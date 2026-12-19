import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def small():
    from src.folio_cache import Bank
    from src.seam_fit import known

    rng = np.random.default_rng(550)
    k, v = [mx.array(rng.normal(size=(2, 54, 12)), dtype=mx.float32) for i in range(2)]
    bank = Bank(54, k, v)
    q = mx.array(rng.normal(size=(2, 18, 12)), dtype=mx.float32)
    idx = mx.array([[0, 1, 3, 7, 10, 14], [1, 2, 7, 8, 11, 12]])
    w = mx.array(rng.uniform(0.25, 7.0, size=(2, 6, 1)), dtype=mx.float32)
    return bank, q, idx, w, known(bank, q, idx, w, 7)


def test_rows():
    from src.folio_data import KEEP_LEFT, KEEP_RIGHT

    bank, q, idx, w, obj = small()
    for i in range(2):
        p = np.exp(np.array(q[i]) @ np.array(bank.key[i]).T / np.sqrt(12))
        p /= p.sum(1, keepdims=True)
        j = np.r_[np.arange(KEEP_LEFT), np.arange(54 - KEEP_RIGHT, 54)]
        f = np.array(idx[i]) + KEEP_LEFT
        a = p[:, f] * np.array(w[i]).T
        r = p[:, j].sum(1, keepdims=True) + a.sum(1, keepdims=True)
        u = np.array(bank.value[i])
        np.testing.assert_allclose(np.array(obj.ratio[i]), r, atol=2e-6)
        np.testing.assert_allclose(np.array(obj.h[i]), a / r, atol=2e-6)
        np.testing.assert_allclose(np.array(obj.y[i]), p @ u, atol=2e-6)
        np.testing.assert_allclose(np.array(obj.base[i]), p[:, j] @ u[j] / r, atol=2e-6)


@pytest.mark.parametrize("how", ["story", "uniform", "zero", "half", "four", "robust"])
def test_value(how):
    from src.folio_fit import take
    from src.seam_fit import value
    from src.seam_law import optimum, value_fit

    bank, _, j, _, data = small()
    v = take(bank.interior()[1], j)
    result, reg = value(data, v, how)
    for i in range(2):
        h, b, y, r, c = [
            np.array(t[i], dtype=float)
            for t in (data.h, data.base, data.y, data.ratio, data.center)
        ]
        prior = np.array(v[i], dtype=float)
        penalty = reg[i].item()
        if how == "robust":
            target = np.stack(
                [
                    optimum(a, w, c[0], data.radius[i].item())[0]
                    for a, w in zip(y, r[:, 0], strict=True)
                ]
            )
            direct = prior + np.linalg.solve(
                h.T @ h + penalty * np.eye(6), h.T @ (target - b - h @ prior)
            )
        else:
            outside = {"half": [0.5], "four": [0.125, 0.375, 0.625, 0.875], "story": [0.0]}.get(how)
            direct = value_fit(h, b, y, r[:, 0], 0 if how == "zero" else c, prior, penalty, outside)
        np.testing.assert_allclose(np.array(result[i]), direct, atol=3e-5, rtol=3e-5)


def test_trial():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_handles import Book
    from src.orbit_first import Case, joint, question
    from src.seam_first import aggregate, evaluate
    from src.seam_fit import METHODS, build

    mx.random.seed(398970)
    model = synthetic(64)
    rng = np.random.default_rng(71)

    def ids(n):
        return rng.integers(0, 256, n).tolist()

    doc = Book(ids(157), ids(154))
    full, memory = build(model, doc, count=33, size=18, limit=19)
    tails = [ids(7), ids(18)]
    rec = evaluate(model, 5, full, memory, tails)
    groups = aggregate(rec)
    assert len(groups) == len(METHODS)
    assert len({r["outside"] for r in groups}) == 1
    assert len({r["bias"] for r in groups}) == 1
    state = [question(model, t, full.offset) for t in tails]
    refs = [joint(Case(full), *x)[0] for x in state]
    for row in groups:
        method = row["method"]
        pred = [joint(Case(memory[method]), *x)[0] for x in state]
        tot = sum(float((x * x).sum().item()) for x in refs)
        err = sum(float(((x - y) ** 2).sum().item()) for x, y in zip(refs, pred, strict=True))
        assert np.isclose(row["relative"], np.sqrt(err / tot), atol=1e-6)
    with pytest.raises(ValueError):
        aggregate(rec + rec)
    with pytest.raises(ValueError):
        evaluate(model, 4, full, memory, [])


def test_bad():
    from src.seam_fit import weights

    with pytest.raises(ValueError):
        weights("other", np.array([0.5]))
    with pytest.raises(ArithmeticError):
        weights("story", np.array([0]))
