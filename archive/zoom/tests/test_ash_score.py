from types import SimpleNamespace

import numpy as np
import pytest

from src.ash import MODES
from src.ash_score import compare
from src.rowan import Input
from src.yew_record import Reply


@pytest.mark.parametrize("seed", range(8))
def test_late(seed):
    rng = np.random.default_rng(seed)
    pack = Input.make([([1, 4], [5, 4, 7, 9]), ([7, 9, 10], [3, 12, 8])])
    active = np.array([[True, False, True, False], [False, False, True, False]])
    valid = np.arange(4) < pack.length[:, None]
    probs = rng.random((2, 4, 5)) * valid[:, :, None]
    rank = np.array([0, 5])

    def make(v):
        y = rng.standard_normal((*pack.ids.shape, 2)).astype("f")
        mask = np.zeros_like(pack.doc)
        mask[pack.doc] = v[valid]
        obs = mask.copy()
        obs[:, 0] = True
        ptr = np.r_[0, np.cumsum(obs.sum(1))]
        return Reply(pack.choose(y, mask, rank), None, None, v, ptr, y[obs])

    baseline = make(valid)
    short = make(active)
    records = list(
        compare(
            pack,
            np.arange(2),
            SimpleNamespace(rank=rank, d=pack.length),
            probs,
            valid,
            short,
            baseline,
            MODES,
        )
    )
    assert len(records) == len(MODES)
    for name, y, info in records:
        assert np.all(y[:, 4] == short.answer[:, 4])
        assert (info["mass_error"] <= info["tv"] + 1.0e-9).all()
        assert np.all(
            info["same"].astype(int) - info["earlier"] == info["gained"].astype(int) - info["lost"]
        )
        if name == "paid":
            assert not info["extended"].any() and not info["restored"].any()
