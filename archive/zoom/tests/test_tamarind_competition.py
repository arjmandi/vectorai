import numpy as np

from src.tamarind_competition import (
    NAMES,
    aggregate,
    choose,
    compare,
    competitors,
    groups,
    students,
    summaries,
)
from src.tamarind_residual import NAMES as EXTRA
from src.tamarind_search import K


def test_precommitted_choices_and_ordinary_indices():
    assert len(NAMES) == len(set(NAMES)) == 864
    p = groups()
    assert [len(g) for g in p.values()] == [18, 108, 120]
    assert set(p["focus"]) < set(p["residual"]) and not set(p["residual"]) & set(p["direct"])
    rng = np.random.default_rng(433)
    x = rng.integers(1, K + 2, size=(864, 192))
    y = np.repeat(np.arange(48), 4)
    d = aggregate(x, y)
    picks = choose(d)
    selected, g = competitors(picks)
    assert selected in p["focus"] and len(g["all_direct"]) == 756 and len(g["all_other"]) == 863
    assert NAMES[selected].replace("_residual_", "_direct_") == NAMES[g["matched"][0]]
    stats = list(summaries(d, "full"))
    assert stats[selected]["hits"] == int((x[selected] <= 8).sum())
    pairs = list(compare(d, "full", picks, 32))
    assert len(pairs) == 7 * len(g)
    for r in pairs:
        k = r["metric"]
        assert np.isclose(r["best"], max(stats[j][k] for j in g[r["against"]]))
        assert np.isclose(r["mine"], stats[selected][k])


def test_candidate_rank_observations():
    a = np.broadcast_to(np.arange(K), (len(EXTRA), 3, K))
    r = students(a, np.array([K - 1, 0, 121]))
    assert (r == [K, 1, K + 1]).all()
