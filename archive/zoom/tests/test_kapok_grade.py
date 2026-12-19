import numpy as np

from src.kapok import Bank, K, merge
from src.kapok_grade import CEILINGS, NAMES, bounds, masks, matches, package, report, wording


def example():
    a, b, c, d, e = (((0, 1),), ((2, 3),), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((4, 5),))
    observations = [
        (a, 0, 0, 1),
        (a, 0, 0, 0),
        (a, 1, 0, 1),
        (b, 6, 0, 1),
        (c, 0, 0, 1),
        (d, 1, 0, 1),
        (e, 4, 0, 1),
        (e, 3, 1, 1),
    ]
    seq, v, s = merge(observations, np.array([[0, 1], [0, 6]]))
    n = np.array(list(map(len, seq)), int)
    u = np.full((len(n), K, 2), -1, "i")
    for j, k in enumerate(seq):
        u[j, : len(k)] = k
    cost = np.asarray([50 if t == c else len(t) for t in seq])
    return Bank(u, u.copy(), n, cost, v, s), list("xyxyzq"), seq


def test_overlaps():
    b, w, seq = example()
    freq = wording(b, w)
    assert freq.tolist() == [2, 2, 2, 2, 1]
    ok = masks(b, freq)
    assert not ok[2, NAMES.index("several_heads")]
    assert ok[2, NAMES.index("union")] and not ok[2, NAMES.index("union_unpooled")]
    assert ok[0, NAMES.index("repeated_window")]
    assert ok[-1, NAMES.index("several_heads")] and not ok[-1, NAMES.index("several_leaders")]
    assert ok[-1, NAMES.index("one_window")] and ok[1, NAMES.index("repeated_wording")]
    assert matches(b, {seq[1]: 50, seq[3]: 2}).tolist() == [False, True, False, True, False]
    # Alternative second component does not rescue the first one.
    assert not matches(b, {((0, 1), (2, 3)): 2}).any()
    assert not matches(b, {((2, 3), (0, 1)): 2}).any()


def test_ceiling_and_denominator():
    b, w, seq = example()
    a, s = bounds(b, w, {seq[1]: 50, ((2, 3), (5, 6)): 2})
    assert a[CEILINGS.index("union")].tolist() == [True, False, True, True]
    assert a[-1].all() and not a[CEILINGS.index("structured")].any()
    assert not a[CEILINGS.index("unique_wording")].any()
    empty, none = bounds(b, w, {})
    rows = [
        ("aa", True, [1, 1, 1, 1, 1, 0, 1, 0, 0, 1], a, s),
        ("aa", True, [1, 0, 0, 0, 0, 0, 1, 0, 1, 1], empty, none),
        ("bb", False, [1, 0, 0, 0, 0, 0, 0, 1, 0, 1], empty, none),
    ]
    data = package(rows, ("all", "seen", "new"))
    stats, candidates, paired = report("all", data["all"], data["all_supply"], draws=200)
    assert all(r["n"] == 3 and r["groups"] == 2 for r in stats)
    assert candidates[NAMES.index("union")]["proposals"] == 15
    gap = next(r for r in paired if r["high"] == "supported" and r["task"] == "screen48")
    assert gap["points"] == 100 / 3 and gap["lo"] == 0 and gap["hi"] == 50


def test_missing():
    b, w, seq = example()
    empty = Bank(**{k: v[:0] for k, v in vars(b).items()})
    out, s = bounds(empty, w, {seq[1]: 50})
    assert not s.any() and not out[:-1].any() and out[-1, 0]
