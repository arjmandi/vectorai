import numpy as np
import pytest

from experiments.council_inputs import DEPTHS, PLANS, check


def test_forecast_validation():
    q = np.zeros((4, 8, 7, 4))
    q[..., 1] = 1.0
    d = dict(
        scores=q,
        teacher=np.arange(4),
        human=np.array([1, 1, 1, 2]),
        hard=np.array([True, False, True, False]),
    )
    rows = [dict(method=m, stop=t, n=4, same=1) for m in PLANS for t in DEPTHS]
    checks = check(rows, [d])
    assert len(checks) == 56 and all(v["correct"] == 3 and v["hard"] == 2 for v in checks)
    with pytest.raises(ValueError):
        check(rows[:-1], [d])
    rows[3]["same"] = 2
    with pytest.raises(ValueError):
        check(rows, [d])
