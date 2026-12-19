from itertools import product

import numpy as np
import pytest

from src.chime_fit import NAMES
from src.fusion import TARGETS
from src.fusion_policy import STATS, Setting, choose, direct, grid, labels, serve, verify
from src.trail_policy import metrics
from tests.test_chime_policy import sample


def enrollment(est, view, raw, ledger):
    chances = direct(view, raw)
    selected = []
    for name, key in product(NAMES, TARGETS):
        rows = list(grid(est, chances, ledger, name, key, (0.0, 0.125, 0.5), (0, 8)))
        selected.extend(choose(rows))
    return selected


def test_select(tmp_path):
    est, view, raw, ledger = sample(tmp_path)
    selected = enrollment(est, view, raw, ledger)
    verify(est, view, raw, ledger, selected)
    chances = direct(view, raw)
    rows = list(grid(est, chances, ledger, "source", "sum", (0.0, 0.125, 0.5), (0, 8)))
    for row in rows:
        g = Setting(**{k: row[k] for k in Setting.__dataclass_fields__})
        mask, _ = serve(est, raw, view, g)
        a = metrics(ledger, mask[None])
        for key in (*STATS, "worst"):
            assert np.isclose(row[key], a[key][0])
    with pytest.raises(ValueError):
        labels(selected[:-1])
    with pytest.raises(ValueError):
        Setting("winner_time_single").checked()
