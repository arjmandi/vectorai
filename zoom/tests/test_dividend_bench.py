from types import SimpleNamespace

import numpy as np
import pytest

from src.beacon_stats import QUALITY
from src.dividend_bench import FIXED, FREE, PRIOR, column, enhance, extend
from src.dividend_policy import ZERO
from src.menu_bound import SCALE, Problem


def artificial():
    body = {}
    exact = []
    for k in ZERO:
        value = 0.5 if k == ZERO[-1] else 1.0
        t = dict(
            panel="a",
            article=0,
            n=2,
            n_late=1,
            n_hard=1,
            f1=2 * value,
            reads=0,
            tokens=0,
            **{t: 0.0 for t in QUALITY},
        )
        body[k] = [dict(t, method=k)]
        exact.append(dict(panel="a", method=k, n=2, **{t: 0 for t in QUALITY}))
    return body, exact


def test_new_zero():
    body, exact = artificial()
    assert len(PRIOR) == 5508 and len(FIXED) == 5513
    task = Problem([[[0] * 5 for _ in PRIOR]], (SCALE,) * 4)
    larger = extend(task, body, exact)
    assert len(larger.blocks[0]) == len(FIXED)
    assert tuple(FREE) == ZERO[:-1]
    with pytest.raises(ValueError):
        extend(task, body, exact[:-1])
    wrong = [dict(t) for t in exact]
    wrong[0]["f1_delta"] = SCALE
    with pytest.raises(ValueError):
        column(body[FREE[0]], wrong)
    values = np.full((17, 9), 0.8)
    panel = SimpleNamespace(name="a", controls={"retrieval_8": body[FREE[0]]})
    prior = np.ones((17, 1)), ["old"] * 9, values, None
    (_, names, table, old), summary = enhance(panel, prior, body)
    assert summary["improved"] == 16
    assert names[0] == FREE[0] and np.all(table[:, 0] == 1.0)
    np.testing.assert_array_equal(old, values)
    np.testing.assert_array_equal(table[:, 1:], values[:, 1:])
