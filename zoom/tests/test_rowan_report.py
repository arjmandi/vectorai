import numpy as np
import pytest

from experiments.rowan_report import intervals
from src.rowan import METHODS


def test_pooled_gain():
    n = np.arange(1, 8)
    shape = (len(METHODS), 3, len(n), 2)
    size = np.broadcast_to(n[:, None] * 5, shape)
    same = np.broadcast_to(n[:, None] * 3, shape).copy()
    same[METHODS.index("plus_effect"), 1, :, 0] += n
    x = dict(pairs=size, same=same, possible=size, context=size - same, pool=size, visible=size)
    r = list(intervals(x, draws=128))
    assert len(r) == 180
    (primary,) = [v for v in r if v["primary"]]
    for k in ("change", "low", "high"):
        assert primary[k] == pytest.approx(10.0)
    assert primary["method"] == "plus_effect"
    assert primary["control"] == "plus_attention"
