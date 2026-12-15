import numpy as np
import pytest

from src.tangent import Memory, response
from src.tangent_metrics import (
    combined,
    draws,
    paired,
    parts,
    predict_many,
    ranking,
    retrieval,
    total,
)


def setup(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(11, 3))

    def make(n):
        return Memory(rng.normal(size=(n, 3)), rng.normal(size=n), rng.normal(size=(n, 4)))

    return q, make(10), make(15)


@pytest.mark.parametrize("scale", [0.001, 1, 7, 90])
@pytest.mark.parametrize("seed", [17, 31, 45])
def test_mixed_heads_and_attribution(scale, seed):
    q, a, b = setup(seed)
    q *= scale
    expected = response(q, Memory(np.vstack((a.k, b.k)), np.r_[a.b, b.b], np.vstack((a.v, b.v))))
    truth = (response(q, a), response(q, b))
    all_rows = predict_many(q, {"a": a, "b": b, "c": a})
    assert all_rows["a"] is all_rows["c"]
    for x, y in zip(expected.as_tuple(), combined(*truth).as_tuple(), strict=True):
        np.testing.assert_allclose(x, y, atol=5.0e-12, rtol=5.0e-12)
    loss = parts(truth, truth)
    assert np.all(total(loss.sum(axis=0))["relative"] == 0)
    swapped = total(parts(truth, truth[::-1]).sum(axis=0))
    np.testing.assert_allclose(swapped["relative"][2], 2)
    assert swapped["relative"][3] < 1.0e-12
    x = total(parts(truth, (truth[0], truth[0])).sum(axis=0))
    np.testing.assert_allclose(x["relative"][2], 1)


def test_ratio_of_sums_and_grouped_draws():
    q, a, b = setup(924)
    t = (response(q, a), response(q, b))
    arr = parts(t, (t[0], t[0]))
    null = parts(t, t)
    w = draws(len(q), 100)
    assert w.shape == (100, len(q)) and np.all(w.sum(axis=1) == len(q))
    np.testing.assert_array_equal(w, draws(len(q), 100))
    stats = paired(null[:, 2], arr[:, 2], w)
    assert stats["lower"] == stats["upper"] == stats["delta"] == -1
    stats = paired(arr[:, 1], null[:, 1], w)
    ref = []
    for draw in w:
        ix = np.repeat(np.arange(len(q)), draw)
        ref.append(np.linalg.norm(t[1].y[ix] - t[0].y[ix]) / np.linalg.norm(t[1].y[ix]))
    np.testing.assert_allclose(
        [stats["lower"], stats["upper"]], np.quantile(ref, [0.00625, 0.99375])
    )
    with pytest.raises(ValueError):
        paired(null[:, 1], arr[:, 2], w)


def test_retrieval_first_source_rank_and_ties():
    doc = np.array([[1.0, 0.0], [1, 0], [0.0, 1.0], [-1.0, 0.0]])
    test = np.eye(2)
    r = ranking(doc, test)
    assert r.tolist() == [[0, 1, 2, 3], [2, 0, 1, 3]]
    data = retrieval(r, r, [{0, 3}, {1}])
    assert (data["n"], data["agree"], data["hit1"], data["hit3"]) == (2, 2, 1, 2)
    assert data["mrr"] == pytest.approx(2 / 3)
    np.testing.assert_array_equal(ranking(doc + 1, test + 1, True), ranking(doc, test, True))
