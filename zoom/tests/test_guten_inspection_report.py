import numpy as np

from experiments import guten_inspection_report as gp
from src.guten_acquire import MENU, NAMES
from src.guten_display import RATES


def trial():
    names = (*MENU, *RATES, "large")
    n = 3, 7, len(names)
    x = np.zeros((*n, 3), "i4")
    h = x.astype(bool)
    charge = np.zeros(n, "i8")
    for j, k in enumerate(names):
        inputs = int(k.removeprefix("read")) if k.startswith("read") else 0
        if k.startswith(("original", "prior")):
            inputs = int(k.removeprefix("original").removeprefix("prior"))
        charge[:, :, j] = inputs
        if inputs >= 16:
            h[:, :, j, 1:] = True
        if k.startswith("choose_"):
            charge[:, :, j] = 4
            h[:, :, j, 1:] = True
        elif k.startswith("prefix_"):
            charge[:, :, j] = 10
            h[:, :, j, 1:] = True
    extra = np.zeros((n[0], n[2]), "i8")
    extra[:, -1] = 2
    return gp.Study(names, x, h, charge, charge, NAMES[1], "large", extra)


def test_matched_comparison(monkeypatch):
    a = trial()
    monkeypatch.setattr(gp, "REPS", 60)
    pairs, mix = gp.analysis(a)
    for r in pairs:
        assert r["average"] == r["low"] == r["high"]
    assert pairs[-1]["relative"] == -1
    assert len(mix) == 6 and mix[2]["group"] == "union"
    assert mix[2]["average"] == 2 / 3 and mix[2]["best"] == 1 / 6 and mix[2]["delta"] == 0.5
    assert mix[5]["best"] == 10 / 24
    row = gp.limits(
        a,
        pairs,
        mix,
        [
            {
                "questions": 21,
                "individual": 84,
                "prefix": 210,
                "full": 672,
                "forced": 70,
                "optimal": 71,
                "same": 8,
            }
        ],
    )[0]
    assert row["retained_both"] and row["mix_pass"] and row["half"]
    totals = list(gp.cost(a))
    assert totals[-1]["joint"] == 6 and totals[-1]["fixed"] == 0
