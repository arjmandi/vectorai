import numpy as np

from src.lupine_grade import FAMILY, HISTORICAL, TAGS
from src.lupine_stats import ABOUT, NAMES, pack, report, summary


def test_reselection_and_exact_denominators_on_small_panels():
    n = 12
    x = np.arange(n)
    replies = np.zeros((n, len(HISTORICAL), 3), bool)
    replies[:, :, 0] = True
    replies[:6, 0, 1] = True
    replies[6:, 1, 1] = True
    p = np.repeat(np.zeros((n, 1, 5), bool), len(HISTORICAL), axis=1)
    p[:6, 0, :] = True
    p[6:, 1, :] = True
    head = np.ones((n, 6), "i1")
    d = dict(head=head, groups=x // 2, flags=x % 2 == 0, past=replies, past_raw=p)
    q = np.zeros((n, len(FAMILY), 3), bool)
    q[:7, :, 0:2] = True
    r = np.zeros((n, len(TAGS), 5), bool)
    r[:7, :, :] = True
    for k, data in pack("eval", d, [r, r], [q, q, q]).items():
        if k not in ("familiar", "other", "eval"):
            continue
        a, b = summary(k, data)
        assert len(a) == len(ABOUT) and len(b) == len(NAMES)
        rows, widths = report(k, data, 100)
        t = next(w for w in rows if w["metric"] == "short_f1" and w["against"] == "previous")
        assert t["controls"] == 210
        assert t["rival"] == 50 and t["lo"] < t["delta"]
        if k == "eval":
            assert t["n"] == n and t["titles"] == n // 2 and abs(t["mine"] - 1400 / 19) < 1e-10
        assert any(z["width"] == "224" and z["against"] == "combined" for z in widths)
