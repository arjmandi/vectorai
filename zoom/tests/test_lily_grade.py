import numpy as np
import pytest
from test_lily_choose import sample

from src.lily_choose import scores
from src.lily_grade import audit, bootstrap, oracle, trajectory


def test_known_labels_and_winner():
    d, m = sample()
    d.update(hit=np.array([0, 0, 1] * 2), ref=np.array([1]), weight=np.ones(2))
    vals = scores(d, m)
    a = list(audit(d, vals, np.array([[2 / 3, 0.0, 1.0]])))
    for row in a:
        if row["method"] in ("known6", "membership", "rank6"):
            assert row["peak"] < 1e-14 and row["regret"] == 0
    with pytest.raises(ValueError):
        list(audit(d, vals, np.array([[0.3, 1.0, 1.0]])))


def test_harm_and_payment():
    order = np.array([[0, 1, 2], [1, 0, 2]])
    y = np.array([[1.0, 0.0, 0.5]])
    p = np.array([[1, 0, 0]], bool)
    t = np.array([[1.0, 2.0, 3.0]])
    path = oracle(order, y)
    assert path.tolist() == [[[0, 0, 0], [1, 0, 0]]]

    def run(x):
        return trajectory(order, x, y, p, t, ~p, p, {})

    a = run(order[None, :, :])
    b = run(path)
    np.testing.assert_array_equal(a["seconds"], [[1.5, 3.0, 6.0]])
    np.testing.assert_array_equal(a["seconds"], b["seconds"])
    np.testing.assert_array_equal(a["lost"], [[0, 0.5, 0.75]])
    np.testing.assert_array_equal(a["ever_drop"], [[0, 0.5, 1]])
    assert not b["lost"].any()
    path[0, 0, 0] = 2
    with pytest.raises(ValueError):
        run(path)


def test_reselection_with_sizes():
    x = np.array([0, 0, 1])
    v = {"top": [0.5, 0.5, 0.5], "one": [1.0, 1.0, 0.0], "two": [0.0, 0.0, 1.0]}
    c = list(bootstrap(x, v, [("top", "expanded", ["one", "two"])], 2000))[0]
    assert c["positive"] == 0
    assert c["rival"] == 2 / 3 and c["lo"] == -0.5 and c["hi"] < 0
    with pytest.raises(ValueError):
        list(bootstrap(x, v, [("top", "other", ["one", "top"])], 2000))
