import numpy as np
import pytest

from experiments.glint_live import audit


def test_audit():
    q = ["abc", "abc def"]
    idx = np.array([1, 0])
    outputs = {"other": [(1, 0.0, 4, 3, 0, 0, 10), (2, 5.0, 0, 4, 2, 1, 0)]}
    actual = {
        k: np.array(v)
        for k, v in dict(
            winner=[2, 1],
            gap=[5.0, 0.0],
            model=[0, 4],
            words=[1, 1],
            cheap=[2, 0],
            checks=[1, 0],
            late=[0, 10],
        ).items()
    }
    assert list(audit("test", q, idx, outputs, {"other": actual}))[0]["late"] == 10
    for key in actual:
        with pytest.raises(ValueError):
            list(audit("test", q, idx, outputs, {"other": {**actual, key: actual[key] + 1}}))
