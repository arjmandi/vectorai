import numpy as np
import pytest

from src.sheet_grade import ballots, document, intervals, summarize


@pytest.mark.parametrize("seed", range(47))
def test_pooled_credit(seed):
    rng = np.random.default_rng(seed + 76)
    n = 2 + seed % 9
    caps = (7, 14, 55)
    data = []
    for i in range(6):
        marks = rng.random((n, 7)) < 0.32
        marks[0, 0] = True
        cost = rng.integers(1, 6, n)
        tag = rng.integers(1, 3, 7) * marks.any(0)
        guess = rng.integers(0, 3, 7) if i else tag
        cues = rng.random(n) < 0.2
        proposed = np.stack(
            [cost.cumsum()[None, :] <= np.array(caps)[:, None], np.zeros((3, n), bool)]
        )
        r = document(proposed, marks, tag, guess, cost, cues, caps)
        data.append(r)
        for k in range(3):
            success = sum(
                int(y > 0 and y == guess[j] and np.all(proposed[0, k, marks[:, j]]))
                for j, y in enumerate(tag)
            )
            assert r["marks"][0, k, 0] == success
            assert np.all(r["marks"][1, :, 0] == 0)
            assert r["marks"][0, k, 6] == proposed[0, k] @ cost
    labels = ["test", "empty"]
    entries, table, x = summarize(data, labels, ["field", "direct"], caps)
    assert entries[-2]["signed"] <= entries[-2]["complete"] + 1.0e-12
    assert entries[-2]["complete"] <= table[-1]["union"] + 1.0e-12
    assert entries[-2]["signed"] == pytest.approx(sum(a["signed"] for a in entries[:6:2]) / 3)
    y = intervals(x, labels, [("test", "empty")], caps, ballots(len(data), reps=120))
    assert y[3]["group"] == "all"
    assert y[3]["delta"] == pytest.approx(entries[-2]["signed"])


def test_sharing_is_a_real_saving():
    mark = np.array([[1, 1, 1], [0, 0, 1]], bool)
    shown = np.array([[[1, 0], [1, 1]]], bool)
    tag = np.array([1, 1, 1])
    r = document(shown, mark, tag, tag, np.array([6, 3]), np.array([False, True]), (6, 9))
    np.testing.assert_array_equal(r["upper"], [2, 3])
    np.testing.assert_array_equal(r["repeat_upper"], [1, 1])
    assert r["total"] == 9 and r["repeated"] == 21
    assert r["marks"][0, 0, 4] == 12
