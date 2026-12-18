import numpy as np

from src.kapok_decide import METHODS
from src.kapok_panel import ANS, BEFORE, POINTERS, PRIOR, pack, report, rivals, summary, unpack


def test_reselection():
    selected = list(range(0, 64, 8))
    for answer, counts in ((True, 810), (False, 382)):
        mine, groups = rivals(selected, answer)
        assert len(groups["direct"]) == counts
        assert all(mine["primary"] not in q for q in groups.values())
        assert len(groups["all_rivals"]) == (len(ANS) if answer else len(POINTERS)) - 1
        assert groups["chosen_binary"] == groups["matched_binary"]
        assert len(groups["learned_direct"]) == (160 if answer else 40)
        assert len(groups["raw"]) == (232 if answer else 58)


def test_paired():
    n = 21
    selected = list(range(0, 64, 8))
    past = dict(
        groups=np.arange(n) // 2, head=np.tile([1, 1, 1, 1, 0, 0], (n, 1)), flags=np.arange(n) < 10
    )
    p = np.zeros((n, len(BEFORE), 5), bool)
    a = np.zeros((n, len(PRIOR), 3), bool)
    x = np.zeros((n, len(METHODS), 5), bool)
    y = np.zeros((n, len(METHODS) * 4, 3), bool)
    p[:6, 0, 0] = 1
    p[:6, 0, 2:] = 1
    p[6:12, 1, 0] = 1
    p[6:12, 1, 2:] = 1
    x[:10, 56, 0] = 1
    x[:10, 56, 2:] = 1
    y[:10, 56 * 4, :2] = 1
    d = pack("eval", past, p, a, x, y, selected)
    assert np.array_equal(d["eval"].sum(0), d["familiar"].sum(0) + d["other"].sum(0))
    assert unpack(d["eval"])[0].shape == (11, 6)
    points, ans = summary("eval", d["eval"])
    assert len(points) == len(POINTERS) and len(ans) == len(ANS)
    assert np.isclose(max(r["f1"] for r in ans), 200 * 10 / 31)
    brief, full = report("eval", d["eval"], selected, draws=500)
    f = next(r for r in brief if r["metric"] == "short_f1" and r["against"] == "direct")
    assert np.isclose(f["delta"], 200 * 10 / 31)
    hit = next(r for r in full if r["against"] == "direct" and r["width"] == "48")
    assert np.isclose(hit["delta"], 400 / 21) and hit["lo"] < 0 < hit["hi"]
