import numpy as np
import pytest

from experiments.punct import retrieve, same
from src.guten import Shelf
from src.guten_clauses import Library
from src.punct_price import ARMS, STAGES, order, space, stored, subset, visit


def test_repeated_out_of_order_requests_and_fallback_intervals():
    s = Shelf.build(
        [
            "Hello no.",
            "Other!",
            "no " * 269,
            "Wait, here. A cut!",
            "Why?",
            "Great news",
            "Oh! " * 70 + "tail " * 123 + "still going?",
            "Other words",
            "Elsewhere.",
        ]
    )
    it = Library.build(s)
    groups = np.r_[len(s.left) - 1, 0, 2, 4, 0, 3, len(s.left) - 1, 7, 9]
    snap, original = subset(s, groups)
    assert len(snap.chunks) == len(set(s.parent[groups]))
    assert len(snap.chunks) < len(s.chunks)
    assert np.array_equal(snap.left + original, s.left[groups])
    for key in ("all_text", "touched_text"):
        assert stored(s, key) is None and space(None) == 0
        for g in (groups, np.arange(len(s.left)), groups[::-1], np.array([], int)):
            same(retrieve(it, g), visit(s, key, None, g, retrieve))


@pytest.mark.parametrize("arm", ARMS)
def test_equivalence(arm):
    if arm.startswith("zstd"):
        pytest.importorskip("zstandard")
    rng = np.random.default_rng(85510)
    s = Shelf.build(
        [
            " ".join(
                rng.choice(
                    [
                        "wrong?",
                        "Ta!",
                        "否。",
                        "no",
                        "hello,”",
                        "new…",
                        "says:",
                        "slow;",
                        "OK",
                        "do—",
                        "go.",
                    ],
                    n,
                )
            )
            for n in (1, 8, 66, 79, 128, 65, 194, 225, 370)
        ]
    )
    ref = Library.build(s)
    value = stored(s, arm)
    for k in (3, 1, 7, 64, 28):
        request = rng.integers(0, len(s.left), k)
        same(retrieve(ref, request), visit(s, arm, value, request, retrieve))
    if arm in ("stream", "packed", "eager"):
        assert space(value) > 0
    if arm == "touched_text":
        with pytest.raises(ValueError):
            visit(s, arm, None, np.array([-1]), retrieve)


def test_balanced_reversal_in_both_passes():
    for stage in STAGES:
        schedules = order(19, stage)
        assert len(schedules) == 2 * len(ARMS)
        for i in range(len(ARMS)):
            assert schedules[i] == schedules[-1 - i][::-1]
            assert set(schedules[i]) == set(ARMS)
            for key in ARMS:
                assert sum(r[i] == key for r in schedules) == 2
    assert order(19, "first")[0] == order(19, "second")[0][::-1]
