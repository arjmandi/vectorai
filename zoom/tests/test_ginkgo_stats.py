import numpy as np

from src.ginkgo import FROZEN, LIMITS, OPTIONS
from src.ginkgo_stats import describe, pack


def test_repeated_title_draws_and_known_effects():
    labels = [
        *("almond_" + a + "_direct_independent_" + b for a in sorted(set(FROZEN)) for b in OPTIONS),
        "almond_address_average_half_mixed_keep",
    ]
    hits = np.zeros((4, len(labels), 3), bool)
    for i, name in enumerate(labels):
        if "cue_free" in name:
            hits[0, i] = True
            hits[1, i] = True
        if "cue_keep" in name:
            hits[0, i] = True
        if "mixed" in name:
            hits[2, i] = True
    d = dict(
        groups=np.array([0, 1, 1, 2]),
        flags=np.zeros(4, bool),
        head=np.ones((4, 4), int),
        hits=hits,
        names=np.array(labels),
        direct=np.ones(len(labels), bool),
        matched=np.ones(len(labels), bool),
    )
    costs = np.ones((4, len(LIMITS), 3), bool)
    costs[1, LIMITS.index("text_wide")] = False
    a = pack("val", d, dict(d, costs=costs))
    counts, changes, effects = describe(a, "val", draws=23)
    assert counts[0]["titles"] == 3 and counts[0]["n"] == 4
    assert (counts[1]["blocked"], counts[1]["won"], counts[1]["lost"]) == (1, 1, 1)
    assert all(t["net"] == t["won"] - t["lost"] for t in changes)
    assert effects[3]["points"] == effects[7]["points"] == -12.5
