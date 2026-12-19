import numpy as np
import pytest

from experiments.jonquil_read import audit
from src.myrtle_data import Panel


def test_recheck_selected_batches_and_padded_margins():
    n = 256
    loc = np.arange(n)
    p = Panel(loc, np.arange(n + 1), loc.reshape(-1, 4))
    a = np.column_stack([loc + 1, loc + 2, loc + 3]).astype("f")

    def run(ids, mask):
        t = a[ids[:, 0]].copy()
        if ids.shape[1] == 512:
            t[0, 0] += 3
        return t

    row = audit(a[p.lookup], p, p, a, run)
    assert row["old_checked"] == 256 and row["pad_flips"] == 16 and row["pad_error"] == 3
    with pytest.raises(ValueError):
        audit(a[p.lookup], p, p, a, lambda x, y: run(x, y) + 1)
