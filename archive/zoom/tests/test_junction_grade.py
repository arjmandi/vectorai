from copy import deepcopy

import numpy as np
import pytest

from src.feather_grade import Quote
from src.junction_grade import METHODS, confirm, rows, summarize


def examples():
    index = np.repeat([3, 5], 5)
    x = np.arange(10)
    origin = np.stack([x % 5, x, x + 1], axis=1)

    def read(success):
        a = (x < success).astype(float)
        return Quote(
            origin + np.array([0, success, success]), np.stack([a, a, x > 0, a * (x > 0)], 1)
        )

    return rows("a", index, {k: read(i + 1) for i, k in enumerate(METHODS)})


def test_pooled():
    t = examples()
    result, paired = summarize(t, {"only": ("a",)}, repeat=100)
    assert result[0]["f1"] == 0.1 and result[-1]["f1"] == 0.8
    assert paired[0]["loss"] == 1 and paired[0]["win"] == 0 and paired[0]["f1"] == -0.1
    assert paired[-1]["loss"] == 7 and paired[-1]["tie"] == 3
    assert paired[0]["source"] == 0
    fake = [
        dict(r, role="opening", method="equilibrium" if r["method"] == "path" else r["method"])
        for r in result
    ]
    confirm(result, fake)
    fake[-1]["em"] = 0.3
    with pytest.raises(ValueError):
        confirm(result, fake)


@pytest.mark.parametrize("k", ["source", "same", "n", "win", "article", "tie"])
def test_checksum(k):
    t = deepcopy(examples())
    t["exchange"][0][k] += 5 if k == "same" else 1
    with pytest.raises(ValueError):
        summarize(t, {"only": ("a",)}, repeat=100)
