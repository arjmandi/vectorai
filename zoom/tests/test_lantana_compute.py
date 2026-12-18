import numpy as np

from experiments.lantana_field import compute, results
from src.lantana import catalogue
from src.lantana_field import STATS
from src.lilac import Input


def test_repeated_displays_and_missing_future():
    # Use longer units so the panel has distinct short and long levels.
    rows = [
        Input(
            " ".join(["No guest stayed in this very long house " + "today " * 14 + "again."] * 6),
            "Who went home?",
        ),
        Input("Yes. No. Maybe.", "Was the guest home?"),
    ]
    _, masks, ptr = catalogue(rows)
    assert 0 < masks[0, 1] < masks[0, 2] < masks[0, 3]
    assert masks[1, 1] == masks[1, 3]
    z = np.random.default_rng(108).normal(size=(ptr[-1], 3)).astype("f")
    observations = masks, ptr, None, z
    n, out, e = compute(rows, observations)
    assert len(results("example", n, out, e)[1]) == len(STATS)
    z[ptr[1] - 1, :] += [20, -40, 70]
    z[ptr[1] :] = 2
    _, alt, _ = compute(rows, observations)
    for k in out:
        assert np.array_equal(out[k][0, :3], alt[k][0, :3])
        assert np.array_equal(out[k][1, 1], out[k][1, -1])
    assert not np.array_equal(out["energy"][0, -1], alt["energy"][0, -1])
