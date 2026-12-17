import numpy as np
import pytest

from experiments.pool_select import select
from src.pool import METHODS


@pytest.mark.parametrize("floor", [False, True])
def test_one_pass_selection(floor):
    rng = np.random.default_rng(42)
    size = (16, len(METHODS), 30, 32)
    data = dict(
        initial=rng.normal(size=size), reply=rng.normal(size=size), bill=np.ones(size, dtype="i4")
    )
    h = np.zeros((*size[:-1], 33, 3), bool)
    h[:, 0] = True
    h[:, 2, :, :, : 2 if floor else 1] = True
    rows, choices = select(data, h)
    assert len(rows) == 339 * 6
    assert len(set(choices["choices"])) == 6
    assert choices["unrestricted"] == ["micro_separate", "fixed0"]
    assert choices["primary"] == ["micro_local", "fixed0"]
    assert sum(r["selected"] for r in rows) == 24
    assert sum(r["primary"] for r in rows) == 1
    assert sum(r["unrestricted"] for r in rows) == 1
