import numpy as np
import pytest

from experiments.maple_report import differences, report
from src.maple_data import Memory, Training, coordinates, targets
from src.maple_eval import ALL, LEARNED, difference, fill, offer, thresholds
from src.rowan import LEVELS, Input


def data(seed=2):
    rng = np.random.default_rng(seed)
    q = np.array([0, 5, 8, 12])
    p = np.array([0, 20, 27, 42])
    x = Memory(
        rng.normal(size=(12, 384)).astype("f2"),
        np.arange(12) + 1,
        q,
        rng.normal(size=(12, 64)).astype("f2") * 0.10,
        rng.random(12).astype("f2"),
        rng.normal(size=(42, 160)).astype("f2") * 0.2,
        np.arange(42) + 10,
        p,
    )
    qid = np.array([0, 0, 1, 1, 2, 2])
    ids = np.array([0, 1, 1, 2, 0, 2])
    ptr = np.r_[0, np.cumsum(np.diff(p)[ids] + 1)]
    raw = rng.normal(size=(ptr[-1], 5))
    for a, b in zip(ptr, ptr[1:], strict=False):
        h = rng.uniform(size=(b - a - 1, 3))
        raw[a + 1 : b, 2:] = h / h.sum(0)
        raw[a, 2:] = 0.0
    return Training(
        "fake", x, qid, ids, np.diff(p)[ids] + np.diff(q)[qid] + 3, ptr, raw.astype("f2")
    )


@pytest.mark.parametrize("seed", range(7))
def test_laws(seed):
    t = data(seed)
    v = np.arange(len(t.ask))
    for part in t.batches(np.random.default_rng(seed), size=3):
        model, y = t.get(part)
        assert np.isfinite(y).all() and not y[~model[-1]].any()
        np.testing.assert_allclose(y.sum(1), 1.0, atol=2.0e-6)
        pair = [
            (
                t.memory.word[t.memory.qp[i] : t.memory.qp[i + 1]],
                t.memory.token[t.memory.dp[j] : t.memory.dp[j + 1]],
            )
            for i, j in zip(t.ask[part], t.addr[part], strict=True)
        ]
        x = Input.make(pair)
        z = fill(x, y)
        assert not z[~x.doc].any()
        values = offer(z)
        assert tuple(values) == LEARNED
        for row in values.values():
            np.testing.assert_allclose(row.sum(1), 1.0, atol=1.0e-6)
        for stats in difference(z, z, x.doc):
            assert not stats["divergence"].any()
            np.testing.assert_allclose(stats["recovered"], stats["best"])
    assert sorted(np.concatenate(t.batches())) == list(v)


def test_mask():
    ptr = np.array([0, 12, 16, 30])
    idx, valid = coordinates(ptr, np.array([1, 0, 2]), np.array([10, 8, 9]))
    assert valid.sum(1).tolist() == [4, 8, 9]
    assert idx[valid].tolist() == [*range(12, 16), *range(8), *range(16, 25)]


def test_bad():
    with pytest.raises(ValueError):
        targets(np.zeros((1, 3, 5)), np.ones((1, 3), bool))
    with pytest.raises(ValueError):
        Training.load("check")
    with pytest.raises(ValueError):
        coordinates(np.array([0, 0]), np.array([0]))


def test_counts():
    shape = (len(ALL), len(LEVELS), 6, 2)
    n = np.full(shape, 10)
    same = np.full(shape, 6)
    same[ALL.index("plus_effect"), 1, :, 0] += 1
    x = dict(
        pairs=n, same=same, possible=n, lost=n * 0, context=n - same, tokens=n * 4, original=n * 8
    )
    d = (x, ALL, LEVELS, list(range(6)))
    out = list(report(d))
    assert len(out) == len(ALL) * 9
    (primary,) = [v for v in differences(d, draws=175) if v["primary"]]
    assert primary["method"] == "plus_effect" and primary["control"] == "plus_attention"
    for k in ("change", "low", "high"):
        assert primary[k] == pytest.approx(5.0)
    pack = Input.make([([9], [3, 4, 5])])
    good = np.array([[0, 0, 2]])
    changed = np.array([[0, 1, 2]])
    op = thresholds(pack.doc, pack, good, changed)
    assert op["context"].all() and not op["lost"].any()


@pytest.mark.parametrize("seed", range(3))
def test_padding_and_prediction(seed):
    mx = pytest.importorskip("mlx.core")
    from src.maple import Selector, forecast, inputs, objective

    t = data(seed)
    with mx.stream(mx.cpu):
        mx.random.seed(seed)
        network = Selector()
        x, y = t.get(np.arange(6))
        with pytest.raises(ValueError):
            forecast(network, x)
        network.eval()
        prob = forecast(network, x)
        assert not prob[~x[-1]].any()
        assert np.isfinite(float(objective(network, inputs(x), mx.array(y))))
        for j in [0, 2, 3, 5]:
            smaller, _ = t.get(np.array([j]))
            reference = forecast(network, smaller)
            np.testing.assert_allclose(
                prob[j, : reference.shape[1]], reference[0], rtol=5.0e-5, atol=1.0e-5
            )
        noise = [v.copy() for v in x]
        for j in (0, 1, 3, 4):
            noise[j][~x[2]] = 19
        for j in (5, 6):
            noise[j][~x[-1]] = 42
        np.testing.assert_allclose(prob, forecast(network, noise), rtol=5.0e-5, atol=1.0e-5)
