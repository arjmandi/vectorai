import numpy as np

from src.hibiscus_fit import choices, matrices, menu, predict
from src.lavender_fit import Supervision
from src.lilac import ANSWERS


def synthetic(n=16):
    rng = np.random.default_rng(1284)
    blank = rng.normal(size=(1, 1, 18))
    train = (rng.normal(size=(n, 3, 6)), np.broadcast_to(blank, (n, 3, 18)))
    probe = (rng.normal(size=(3, 4, 6)), np.broadcast_to(blank, (3, 4, 18)))
    truth = Supervision(
        np.arange(n * 3) % 4 - 1, np.arange(n * 3) // 4, np.repeat(np.arange(n * 3 // 4), 4)
    )
    return train, probe, truth


def test_inference_depends_only_on_one_request_and_earlier_steps():
    train, query, truth = synthetic()
    first = list(predict(train, truth, query, "current"))
    other = tuple(v.copy() for v in query)
    other[0][0, 3] = 3
    other[0][1:] = 0
    second = list(predict(train, truth, other, "current"))
    assert [v[0] for v in first] == menu()[:87]
    for (a, x, meta), (b, y, r) in zip(first, second, strict=True):
        assert meta == r and a == b
        assert np.allclose(x[0, :3], y[0, :3], rtol=0, atol=1e-12)


def test_feature_history_and_choice():
    rng = np.random.default_rng(712)
    n = 8
    score = rng.normal(size=(n, 4, 67, 3))
    score[:, 2] = score[:, 1]
    raw = dict(
        words=np.tile([0, 5, 5, 150], (n, 1)),
        score=score,
        tags=["ordinary", "joint", "letter", "ridge_a_0_b", "ridge_a_4_b", "boost_r_letter"]
        + ["x"] * 61,
    )
    for k in ("current", "products", "previous"):
        x, q = matrices(raw, k)
        assert np.array_equal(x[:, 1], x[:, 2])
        assert (x[:, 0] == 0).all() and (q == q[:, :1]).all()
        before = score[:, 3].copy()
        score[:, 3] = -before
        y, r = matrices(raw, k)
        score[:, 3] = before
        assert np.array_equal(x[:, :3], y[:, :3]) and np.array_equal(r, q)
    rows = [
        dict(
            PassageID=i // 4,
            QuestionID=i // 4,
            PassageEditID=i % 4,
            sentence2="one",
            label=ANSWERS[i % 3],
        )
        for i in range(n)
    ]
    votes = np.zeros((n, 4, len(menu())), "i")
    votes[:, :, 1] = np.arange(n)[:, None] % 3
    v = choices(rows, votes)
    assert v[0]["index"] == 1 and v[0]["total"] == 6 and v[0]["pool"] == 135
    assert v[-1]["group"] == "direct" and v[-1]["pool"] == 108
