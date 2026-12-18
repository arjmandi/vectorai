import numpy as np

from experiments.tarragon_resolution import report, survey
from src.tarragon import Space


def test_count_unsupported_and_lift_agreement():
    a = np.array([[1, 1], [0, 0], [1, 0], [0, 1], [1, 1], [0, 1]], "u1")
    x = np.array([[1, 2, 0, 1], [3, 4, 0, 2], [4, 6, 1, 1]], "i")
    p = np.repeat(np.array([[0.4], [0.23], [0.57]]), 4, axis=1)
    q = np.array([0.6, 0.1, 0.5, 0.5, 0.5, 0.1])
    s = Space(((1, 2), (4, 6)), x, p, a, np.array([0, 2]), q, q, np.ones(6), 2)
    d, v = survey(s)
    assert d["states"] == 3 and d["groups"] == 2 and d["unsupported"] == 1
    assert d["occurrences"] == 4 and d["largest"] == 2 and d["measure_error"] < 1e-14
    assert v[-1]["maximum"] == 0 and v[0]["absolute"] > v[-2]["absolute"] and v[-2]["gap"] < 1.0e-11
    desc, rows = report("toy", "small", [(None, s), (None, s)])
    assert desc[0]["n"] == 2 and rows[0]["total"] == 6
    for v in rows:
        assert v["n"] == 2 and v["mean"] == v["maximum"]
