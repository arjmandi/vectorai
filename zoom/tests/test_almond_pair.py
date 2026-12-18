import numpy as np
import pytest

from src import tarragon_labels
from src.almond_pair import INDEX, TESTED, answer, formula, paired, split
from src.almond_panel import READERS, WIDTH, new_labels
from src.caraway_stats import ordered
from src.chervil_field import METHODS
from src.fennel import NAMES


def test_f1_and_denominator():
    h = np.tile([8, 3, 4, 3], (3, 1))
    q = np.zeros((3, len(READERS), len(METHODS), 2, 2), "i2")
    q[:, 0, INDEX, 1] = [4, 3]
    q[:, 1, INDEX, 1] = [[4, 4], [4, 2], [4, 3]]
    x = np.column_stack([h, q.reshape(3, -1)])
    f = formula(x.sum(0))
    assert f[INDEX, 1] == 75 and f[0, 0] == 0
    rows = answer("val", h, q, 100)
    r = next(t for t in rows if t["against"] == "chervil" and t["width"] == "short")
    assert r["delta"] == -75 and r["n"] == 24 and r["titles"] == 3


def test_held_comparisons():
    n = 2
    m = 1502
    a = np.zeros((n, 4 + WIDTH * 2 + 3 * m), "i2")
    a[:, :4] = 1
    old = dict(val=a)
    b = np.zeros((n, len(TESTED) * (WIDTH + 3 * len(NAMES))), "i2")
    b[0, -1] = 1
    data = dict(val=ordered(np.column_stack([a, b])))
    assert split(data, old, "val")["val"][:, -1].tolist() == [0, 1]
    direct = np.arange(m) < 930
    matched = np.arange(m) < 616
    names = np.array(
        [*tarragon_labels.NAMES, *[str(j) for j in range(len(tarragon_labels.NAMES), m)]]
    )
    before = dict(names=names, direct=direct, matched=matched)
    info = {k: np.concatenate([before[k], v]) for k, v in new_labels(TESTED).items()}
    rows = paired(data["val"], a, info, "val", np.zeros(len(READERS), "i"), draws=8)
    assert any(r["against"] == "matched" and r["width"] == "mean" for r in rows)
    data["val"][0, 0] = 2
    with pytest.raises(ValueError):
        split(data, old, "val")
