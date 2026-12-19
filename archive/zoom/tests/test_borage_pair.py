import numpy as np

from src.borage_pair import DISPLAY, FIRST, NAMES, QA, group, report, unpack


def test_equal_policies_and_one_adaptation():
    x = np.zeros((6, 4 + 4 * len(QA) + 3 * len(DISPLAY)), dtype="i1")
    h, qa, v = unpack(x)
    h[:] = 1
    qa[:, :, 0, :] = 1
    qa[:2, :, 1, :] = 1
    v[:2, :, :] = 1
    v[2:4, len(NAMES) + FIRST, :] = 1
    rows = [(str(j // 2), j < 3, k) for j, k in enumerate(x)]
    data = group(rows, "eval", NAMES[FIRST])
    assert len(data["eval"]) == 3 and len(data["other"]) == 2 and len(data["familiar"]) == 2
    table = report(data, "eval", 250)
    for r in table:
        if r["metric"] == "answer":
            assert r["delta"] == 0 and r["lo"] == r["hi"] == 0
        else:
            assert np.isclose(r["delta"], 100 / 3)
    assert len(table) == 92
