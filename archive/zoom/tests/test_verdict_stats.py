from copy import deepcopy

import pytest

from src.menu_bound import SCALE
from src.verdict_bounds import SETS, audit, proof, validate
from src.verdict_policy import COLLECTIONS, ORDER, PANELS
from src.verdict_stats import report


def artificial():
    columns = {}
    sizes = {}
    articles = {k: [] for k in ORDER}
    for panel, n in PANELS.items():
        sizes[panel] = [n] * 4
        columns[panel] = {}
        for name in ORDER:
            k = int(name[-1]) if name in SETS["adaptive_count"] else 4
            rate = 8 - k
            if name.startswith("utility_locator") and 0 < k < 8:
                rate = max(0, rate - 1)
            if name.startswith("adaptive_") and 0 < k < 8:
                rate = max(0, rate - 2)
            v = rate * SCALE * n // 50
            columns[panel][name] = [k * n * SCALE, v, v, v, v]
            a = n - v / SCALE
            articles[name].append(
                dict(
                    panel=panel,
                    article=0,
                    n=n,
                    n_late=n,
                    n_hard=n,
                    reads=n * k,
                    tokens=n * 178 * k,
                    f1=a,
                    source=a,
                    late=a,
                    hard=a,
                    equal=a,
                    contains=a,
                    f1_delta=a - n,
                    late_delta=a - n,
                    hard_delta=a - n,
                    source_delta=a - n,
                )
            )
    return columns, sizes, articles


def test_frontier():
    c, d, a = artificial()
    items = [proof(p, t, d, c) for p in COLLECTIONS for t in SETS]
    out = validate(items, a)
    assert [r["reads"] for r in out["limits"]] == [7.5, 6.5, 5.5] * 6
    wrong = deepcopy(items[1])
    wrong["columns"][0][1] += 100 * SCALE
    with pytest.raises(ValueError):
        audit(wrong, a)
    wrong = deepcopy(items[5])
    wrong["prices"][0] = [0, 0]
    with pytest.raises(ValueError):
        audit(wrong, a)
    with pytest.raises(ValueError):
        validate(items[:-1], a)


def test_paired():
    _, _, a = artificial()
    out = report(a, replicates=2)
    assert len(out["intervals"]) == len(ORDER) * 12 * 6
    for v in out["expanded"]:
        assert v["estimate"] == pytest.approx(-(0.04 if v["set"] == "adaptive_count" else 0.02))
        assert v["lo"] == v["hi"]
