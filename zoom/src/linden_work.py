"""Separate legal reply positions from the actual row and attention counts."""

import numpy as np

from .aspen import multiply
from .guten import check
from .linden import SCALES
from .linden_bill import DRAWS, SEED, names

CASES = ("active", "padded", "both")
FIELDS = ("source", "f1")
RIGHTS = ("common", "book")


def rights(key):
    if key[0] != "aspen" or key[-1] in ("full", "masked", "omit"):
        return "common"
    if key[-1].startswith("oracle") or key[-1] == "aligned":
        return "extra"
    check(key[-1] in ("book3", "book6", "book9", "book12", "half", "quarter", "late"))
    return "book"


def price(key, row, last):
    if key[0] == "pine":
        a, b = last
        check(a == int(row["last"]) and b >= a)
        x = multiply(int(row["token_layers"]), int(row["attention_pairs"]), a)
        y = multiply(int(row["padded_layers"]), int(row["padded_pairs"]), b)
    else:
        pre = "charged_" if key[0] == "linden" else ""
        x = int(row[pre + "mac"])
        y = int(row["padded_" + pre + "mac"])
    check(0 < x <= y)
    return x, y


def affordable(cost, budget, case):
    check(case in CASES)
    mask = cost <= budget
    return mask.all(1) if case == "both" else mask[:, CASES.index(case)]


def interval(z):
    lo, hi = np.quantile(z[1:], [0.025, 0.975])
    return dict(
        delta=z[0],
        low=lo,
        high=hi,
        positive=int(lo > 0),
        strict=int(z[0] >= -1e-10),
        tolerance=int(z[0] >= -1 - 1e-10),
        lower_tolerance=int(lo >= -1),
    )


def evaluate(stage, labels, cost, profiles, counts):
    check(len(labels) == len(set(labels)) and cost.shape == (len(labels), 2))
    check(profiles.shape == (48, len(labels), 2) and counts.shape == (48,) and counts.sum() == 1024)
    check(np.all((profiles >= 0) & (profiles <= counts[:, None, None] + 1e-10)))
    rng = np.random.default_rng(SEED)
    shares = np.vstack((np.ones(48, int), rng.multinomial(48, np.full(48, 1 / 48), size=DRAWS)))
    y = (
        (shares @ profiles.reshape(48, -1)).reshape(1 + DRAWS, len(labels), 2)
        * 100
        / (shares @ counts)[:, None, None]
    )
    full = np.array([k[2] == "full" for k in labels])
    base = labels.index(("poplar", "adapted", "full", 1.0, "omit"))
    orig = labels.index(("poplar", "original", "full", 1.0, "omit"))
    check((cost[full] == cost[base]).all())
    methods = np.array([rights(k) for k in labels])
    check((methods[full] == "common").all())
    refer = dict(original=y[:, orig], adapted=y[:, base], strongest=y[:, full].max(1))
    other = [names(k) for k in labels]
    results = []
    cap = []
    for category in RIGHTS:
        allow = methods == "common" if category == "common" else methods != "extra"
        for case in CASES:
            for fraction in SCALES:
                me = labels.index(("linden", "flux", "heat", fraction, "both"))
                subset = allow & affordable(cost, cost[me], case)
                check(subset[me])
                subset[me] = False
                ix = np.flatnonzero(subset)
                check(len(ix) > 0)
                z = y[:, ix].max(1)
                leader = ix[np.argmax(y[0, ix], axis=0)]
                gain = y[:, me] - z
                for j, metric in enumerate((*FIELDS, "both")):
                    s = int(gain[0].argmin()) if j == 2 else j
                    results.append(
                        dict(
                            stage=stage,
                            rights=category,
                            case=case,
                            rate=fraction,
                            metric=metric,
                            compared=FIELDS[s],
                            n=len(ix),
                            leader=other[leader[s]],
                            mine=y[0, me, s],
                            rival=z[0, s],
                            **interval(gain.min(1) if j == 2 else gain[:, j]),
                            seed=SEED,
                            draws=DRAWS,
                        )
                    )
            half = allow & affordable(2 * cost, cost[base], case)
            ix = np.flatnonzero(half)
            check(len(ix) > 0)
            for ref, v in refer.items():
                # Same candidate must clear both quality requirements, including in each draw.
                margins = (y[:, ix] - v[:, None, :]).min(2)
                champion = ix[np.argmax(margins[0])]
                margin = margins.max(1)
                f1 = ix[np.argmax(y[0, ix, 1])]
                for key in ("best_joint", "best_f1", "flux_0.25"):
                    pick = champion if key == "best_joint" else f1
                    if key == "flux_0.25":
                        pick = labels.index(("linden", "flux", "heat", 0.25, "both"))
                        check(half[pick])
                    x = (
                        (y[:, pick] - v).min(1)
                        if key == "flux_0.25"
                        else (
                            margin
                            if key == "best_joint"
                            else (y[np.arange(len(y)), ix[y[:, ix, 1].argmax(1)]] - v).min(1)
                        )
                    )
                    check(abs(x[0] - min(y[0, pick] - v[0])) < 1e-10)
                    cap.append(
                        dict(
                            stage=stage,
                            rights=category,
                            case=case,
                            reference=ref,
                            n=len(ix),
                            rule=key,
                            winner=other[pick],
                            source=y[0, pick, 0],
                            f1=y[0, pick, 1],
                            ref_source=v[0, 0],
                            ref_f1=v[0, 1],
                            active=cost[pick, 0] / cost[base, 0],
                            padded=cost[pick, 1] / cost[base, 1],
                            **interval(x),
                            seed=SEED,
                            draws=DRAWS,
                        )
                    )
    return results, cap
