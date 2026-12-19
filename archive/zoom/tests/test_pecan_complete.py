import numpy as np
import pytest

from src.pecan import Draws
from src.pecan_complete import certify


def test_nonpositive_bids_terminate_and_saturation_is_reported():
    demand = Draws.make(np.arange(2), np.array([[1, 1], [0, 2], [2, 0]]), np.array([2, 4, 0]))
    order = np.array([[0, -1], [0, -1]])
    raw = np.zeros((2, 2, 7))
    raw[:, 0, 6] = 11
    credit = np.array([[0.4, 0], [0.5, 0]])
    z = dict(
        credit=credit,
        peak=credit,
        posterior=credit,
        raw=raw,
        paid_nonempty=credit > 0,
        cost=np.full((2, 2), 11),
        order=order,
        depth=np.ones(2, int),
        price=credit,
    )
    e = dict(
        z,
        offers=np.array([0.0, -0.12]),
        cells=np.zeros((2, 2)),
        nonempty=credit > 0,
        asked=np.zeros(0, int),
        ranked=np.zeros(0, int),
        sizes=np.zeros(0, int),
    )
    t = certify(z, e, demand)
    assert t["extra"] == 0 and t["saturated"] == 1 and t["verified"] == 4
    with pytest.raises(ValueError):
        certify(z, dict(e, offers=np.array([0.0, 0.1])), demand)
    with pytest.raises(ValueError):
        certify(z, dict(e, peak=credit + 0.1), demand)
