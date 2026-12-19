"""Train only the original 80-column calibrator on each matched tune-queue proposal."""

import sys

import numpy as np

from src import cherry, mango, pansy, quince
from src.cashew import Parameters
from src.data import squad
from src.guten import check
from src.papaya_order import prob
from src.sumac import MODES
from src.switch import HOME, archive, publish
from src.velocity_store import check_seals

from .common import tokens
from .pansy_fit import labeled


def isolated(d, j, leader):
    y = d.copy()
    off = np.arange(8) != leader[:, None]
    for k in ("scores", "choices"):
        y[k] = d[k][j : j + 1].copy()
        y[k][:, off] = np.nan
    return y


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "SWITCH-PLAN",
        "SWITCH-CALIBRATION",
        "MANGO-CORE",
        "PANSY-TUNE-INPUT",
        "QUINCE-CORE",
        "CASHEW-ASSETS",
        "CHERRY-CORE",
    )
    if act == "verify":
        check_seals("SWITCH-FIT")
    HOME.mkdir(exist_ok=True)
    stage = "tune"
    obs = pansy.reopen(stage, "input")
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    scores, good, article = labeled(obs, stage)
    check(scores.shape == (3, 2048) and len(np.unique(article)) == 48)
    base, rich, weak = (
        prob(q["source"][quince.NAMES.index(n)])
        for n in ("blend_75", "gather_field", "rescue_field")
    )
    leader = cherry.compact(base)
    check(np.array_equal(leader, obs["chosen"]))
    docs = squad(stage).docs
    old = Parameters.load().fit
    rows = []
    for j, m in enumerate(MODES):
        x = isolated(d, j, leader)
        loc, design = cherry.select(x, base, rich, weak, q["opening"], docs, tokens)
        expected = obs["scores"][j][:, cherry.COLUMNS[1]].copy()
        check(np.array_equal(loc[:, 1], leader) and np.array_equal(design, expected))
        fitted, _ = cherry.Calibration.fit(expected[good], scores[j, good])
        pred = fitted.apply(expected)
        if j == 0:
            check(m == "solve")
            err = float(np.max(abs(old.apply(expected) - pred)))
            check(err < 1e-10, "original calibrator changed")
        else:
            err = ""
        h = archive("fit_" + m, vars(fitted), act == "export")
        rows.append(
            dict(
                mode=m,
                proposals=len(good),
                used=good.sum(),
                articles=len(np.unique(article)),
                columns=design.shape[1],
                avg=float(pred.mean()),
                solve_error=err,
                sha=h,
            )
        )
    publish("fit", rows, act == "export")
    print(act, len(rows), rows[0])


if __name__ == "__main__":
    run(*sys.argv[1:])
