import numpy as np

from src.hibiscus_grade import evaluate


def test_reselect_maximum_each_width_and_fixed_at_each_draw():
    x = np.array(
        [[[0, 5, 0], [1, 2, 1], [0, 2, 1], [2, 0, 3]], [[0, 0, 5], [2, 0, 1], [3, 0, 1], [0, 1, 1]]]
    )
    n = np.array([5, 5])
    w = np.array([[1, 1], [2, 0], [0, 2]], dtype="f")
    methods = [("p", 0, "many", [1, 2], False), ("p", 0, "one", [1, 2], True)]
    args = (["us", "a", "b"], x, n, w, methods, "groups", False)
    rows = evaluate(*args, 1)
    assert rows == evaluate(*args, 88)
    fixed = {r["width"]: r for r in rows if r["against"] == "one"}
    free = {r["width"]: r for r in rows if r["against"] == "many"}
    assert fixed[224]["leader"] == "b" and fixed[48]["leader"] == "b"
    assert np.isclose(fixed["mean"]["reference"], (2 + 2 + 4) * 10 / 3)
    assert np.isclose(free["mean"]["reference"], (2 + 2 + 4) * 10 / 3)
    assert np.isclose(free["mean"]["low"], (-4 * 0.975 + 2 * 0.025) * 20 / 3)
    assert fixed["mean"]["low"] > free["mean"]["low"]
