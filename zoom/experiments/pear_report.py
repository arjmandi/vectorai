"""Cross-check the published aggregates and bound the whole fixed-policy frontier."""

import sys

import numpy as np

from src.pear import CONTROLS, FAMILIES, grid
from src.pear_budget import SCORES, TOLERANCE, assess, choose, mixture, rank
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals
from src.yew import METHODS

from .common import write


def table(rows, selected, stage):
    rules = grid()
    n = len(CONTROLS) + len(METHODS)
    indices = tuple(range(len(rules))) if stage == "tune" else (*range(n), *selected[:3])
    check(tuple(int(r["index"]) for r in rows) == indices)
    y = np.array([[float(r[k]) for k in SCORES] for r in rows])
    work = np.array([int(r["token_layers"]) for r in rows])
    relative = work / work[len(CONTROLS)]
    loss = assess(y, y[0])
    allcost = np.array([int(r["attention_pairs"]) for r in rows])
    for i, r in enumerate(rows):
        check(
            r["stage"] == stage
            and r["policy"] == rules[indices[i]].tag
            and r["kind"] == rules[indices[i]].kind
        )
        check(
            abs(loss[i] - float(r["shortfall"])) < 1e-12
            and int(r["meets"]) == int(loss[i] <= 1e-12)
        )
        check(
            int(r["n"]) == 2048
            and int(r["n_late"]) > 0
            and int(r["n_hard"]) > 0
            and int(r["articles"]) >= 30
        )
        check(abs(relative[i] - float(r["fraction"])) < 1e-12 and work[i] > 0 and allcost[i] > 0)
        check(sum(int(r["layout" + str(j)]) for j in range(len(METHODS))) == int(r["reads"]))
    fixed = list(range(len(CONTROLS), n))
    chosen = min(fixed, key=lambda i: rank(loss[i], work[i], y[i, 0], i))
    if stage == "tune":
        check(chosen == selected[3])
    share = []
    lp = []
    bounds = {}
    for tag, group in (
        ("fixed", fixed),
        ("expanded", [*fixed, 0]),
        ("including_controls", [*fixed, *range(len(CONTROLS))]),
    ):
        test = mixture(y[group], relative[group], y[0] - TOLERANCE)
        check(test.feasible or tag == "fixed")
        bounds[tag] = test
        for weight, k in zip(test.weight, group, strict=True):
            share.append(dict(stage=stage, menu=tag, name=rows[k]["policy"], weight=float(weight)))
        lp.append(
            dict(
                stage=stage,
                menu=tag,
                feasible=int(test.feasible),
                objective="fraction" if test.feasible else "shortfall",
                lower=test.lower,
                upper=test.upper,
                gap=test.upper - test.lower,
                rho=float(test.weight @ relative[group]),
                **dict(zip(SCORES, test.mean, strict=True)),
                **{"dual_" + k: dual for k, dual in zip(SCORES, test.multiplier, strict=True)},
            )
        )
    reports = []
    for k in (*range(n), *selected[:3]):
        pos = indices.index(k)
        r = rows[pos]
        label = (
            "reference"
            if pos == 0
            else "control"
            if pos < len(CONTROLS)
            else "fixed"
            if pos < n
            else r["kind"]
        )
        floor = loss[pos] <= 1e-12
        reports.append(
            dict(
                role=label,
                choice=int(k in selected),
                best_fixed=int(pos == chosen),
                **r,
                **{"delta_" + z: d for z, d in zip(SCORES, y[pos] - y[0], strict=True)},
                attention_relative=allcost[pos] / allcost[len(CONTROLS)],
                halves=int(floor and relative[pos] <= 0.5),
                **{
                    "beats_" + name: int(
                        floor and test.feasible and relative[pos] < test.lower - 1e-9
                    )
                    for name, test in bounds.items()
                },
            )
        )
    return reports, lp, share


def uncertainty(stage, rows, selected):
    records = receipt("pear_" + stage + "_articles")
    m = int(rows[0]["articles"])
    pairs = {int(r["index"]): r for r in rows}
    keys = ("n", "n_late", "n_hard", "exact", *SCORES, "token_layers", "attention_pairs")
    q = {k: np.full((m, len(keys)), np.nan) for k in pairs}
    for r in records:
        i, j = int(r["index"]), int(r["article"])
        check(r["stage"] == stage and 0 <= j < m and np.isnan(q[i][j]).all())
        q[i][j] = [float(r[k]) for k in keys]
    z = np.array([keys.index("n_" + k if "n_" + k in keys else "n") for k in SCORES])
    for i, v in q.items():
        check(np.isfinite(v).all() and (v >= 0).all() and np.array_equal(v[:, :3], q[0][:, :3]))
        a = v.sum(0)
        r = pairs[i]
        check(
            np.array_equal(a[:3], [int(r[k]) for k in keys[:3]])
            and abs(a[3] / a[0] - float(r["exact"])) < 1e-12
        )
        check(np.max(np.abs(a[4:8] / a[z] - [float(r[k]) for k in SCORES])) < 1e-12)
        check(np.array_equal(a[8:], [int(r[k]) for k in keys[8:]]))
    rng = np.random.default_rng(907001 + (stage == "check"))
    draws = rng.multinomial(m, [1 / m] * m, size=10000)
    denominators = draws @ q[0][:, z]
    out = []
    comp = [(i, 0) for i in q if i != 0] + [
        (selected[0], k) for k in (*range(1, len(CONTROLS) + 1), *selected[1:])
    ]
    for i, j in comp:
        diff = q[i][:, 4:8] - q[j][:, 4:8]
        values = draws @ diff
        for a, k in enumerate(SCORES):
            ok = denominators[:, a] > 0
            samples = values[ok, a] / denominators[ok, a]
            lo, hi = np.quantile(samples, [0.025, 0.975])
            out.append(
                dict(
                    stage=stage,
                    policy=pairs[i]["policy"],
                    control=pairs[j]["policy"],
                    score=k,
                    delta=diff[:, a].sum() / q[0][:, z[a]].sum(),
                    lower=lo,
                    upper=hi,
                    draws=int(ok.sum()),
                    n=int(q[0][:, z[a]].sum()),
                    articles=int((q[0][:, z[a]] > 0).sum()),
                )
            )
    return out


def main(verify):
    check_seals("PEAR-REPORT-CODE", "PEAR-CHOICE", "PEAR-SCORES", "PEAR-CORE", "PEAR-BUDGET")
    choice = receipt("pear_choice")
    k = choose(receipt("pear_tune_scores"))
    check(
        tuple(r["family"] for r in choice) == FAMILIES
        and tuple(int(r["index"]) for r in choice) == k
    )
    out = {"pear_" + name: [] for name in ("summary", "mixtures", "shares", "paired")}
    for stage in ("tune", "check"):
        scores = receipt("pear_" + stage + "_scores")
        rows, lp, s = table(scores, k, stage)
        out["pear_summary"].extend(rows)
        out["pear_mixtures"].extend(lp)
        out["pear_shares"].extend(s)
        out["pear_paired"].extend(uncertainty(stage, rows, k))
        print(stage, [(r["policy"], r["meets"], r["fraction"]) for r in rows if r["choice"]])
        print([(r["menu"], r["objective"], r["upper"]) for r in lp])
    for name, rows in out.items():
        if verify:
            check(receipt(name) == [{k: str(v) for k, v in r.items()} for r in rows])
        else:
            write(name, rows)


if __name__ == "__main__":
    main({"verify": True, "report": False}[sys.argv[1]])
