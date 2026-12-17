import numpy as np
import pytest

from experiments.pool_capture import SHAPES, separate
from src.pool import METHODS
from src.pool_rank import combine


def test_independent_observations():
    plans = {}
    for i, k in enumerate(METHODS):
        a = np.arange(32)[None, :] + i + np.zeros((2, 1), int)
        plans[k] = dict(ids=a, lo=a, hi=a + 5)
    q, j, rev = combine(plans)
    assert len(j) == 74
    data = {s: np.zeros((len(q), *shape)) for s, shape in SHAPES.items()}
    co = data["coords"]
    co[:, :2] = np.column_stack([j, j + 1])
    co[:, 2:] = [0, 1, 1, 2, 2, 7]
    data["starts"][:, 0, 2] = 0.8
    data["reader_work"][:] = [7, 1]
    data["raw"][:] = q
    a = dict(separate(plans, rev, data))
    for k, item in a.items():
        assert (item["coords"][:, :, 0] == plans[k]["ids"]).all()
        assert (item["reply_raw"] == np.arange(2)[:, None]).all()
    data["margin"][0] = 10
    with pytest.raises(ValueError):
        list(separate(plans, rev, data))
