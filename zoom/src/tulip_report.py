"""Report every budget, same-model thinning, simpler responses and a reselected envelope."""

import numpy as np

from .azalea_compare import compare, weights
from .guten import WIDTHS
from .guten_windows import QUANTUM
from .petal import check
from .tulip_display import ESTIMATES, MENUS, SOLVERS
from .tulip_forecast import STEPS
from .tulip_grade import CHECKS, LABELS, groups


def summaries(split, a, acquisition, selected):
    names = a["names"].tolist()
    metrics = a["totals"].sum(0)
    losses = a["losses"].sum(0)
    n = 30 * len(a["books"])
    scores = []
    proofs = []
    for j, k in enumerate(names):
        base = k.split("_")[0]
        if k not in MENUS:
            level = STEPS[selected.split("_")[0]][1]
        else:
            level = 0 if base == "margin" else STEPS[base][1]
        for h, width in enumerate(WIDTHS):
            z = dict(zip(LABELS, metrics[j, h], strict=True))
            good = int(z.pop("hit"))
            check(0 <= good <= n and 0 <= z["words"] <= n * width and 0 <= z["affected"] <= n)
            scores.append(
                dict(
                    split=split,
                    method=k,
                    width=width,
                    n=n,
                    hits=good,
                    pct=100 * good / n,
                    words=z.pop("words") / n,
                    pieces=z.pop("pieces") / n,
                    predicted=z.pop("predicted") / QUANTUM / n,
                    **z,
                    all_lost=losses[j, 0],
                    all_cases=losses[j, 1],
                    grid=level,
                    prompts=acquisition[level],
                )
            )
    for j, key in enumerate((*ESTIMATES, *names[len(MENUS) :])):
        values = a["certificates"][:, j]
        z = dict(zip(CHECKS, values.sum(0), strict=True))
        z["maxgap"] = values[:, -1].max()
        q = 3 * QUANTUM * n
        proofs.append(
            dict(
                split=split,
                estimate=key,
                n=n,
                **z,
                score=z["lower"] / q,
                remaining=(z["upper"] - z["lower"]) / q,
                max_gap=z["maxgap"] / (3 * QUANTUM),
            )
        )
    return scores, proofs


def contrasts(names, data, old, prior, choice, earlier):
    subj = choice["policy"]
    masks = groups(names)
    w = weights(len(data))
    labels = list(names) + list(old)
    check(len(labels) == len(set(labels)))
    z = np.concatenate((data, prior), axis=1)
    check(z.shape == (60, len(labels), 3) and np.isfinite(z).all())
    rows = []

    def add(tag, others, subject=subj):
        check(subject not in others and len(others) == len(set(others)) > 0)
        rivals = z[:, [labels.index(k) for k in others]]
        rows.extend(compare(w, tag, subject, z[:, labels.index(subject)], others, rivals))

    def where(flag):
        return [k for k, v in zip(names, flag, strict=True) if v]

    own, tail = subj.split("_", 1)
    legal = [k for k in old if not k.endswith(".unprotected")]
    closed = [k for k in legal if k.startswith(("magnolia.", "azalea.", "gardenia."))]
    base = where(masks["direct"])
    others = [k for k in MENUS if k != subj]
    add("earlier", legal)
    add("recent_protected", closed + base)
    add("combined", legal + base)
    add("all_other", legal + others + ["sentences"])
    add(
        "incl_unprotected",
        legal + others + ["sentences", "unprotected"] + [k for k in old if k not in legal],
    )
    add(
        "ordered_direct",
        where(masks["direct"] & masks["ordered"])
        + [k for k in closed if not k.endswith("__independent")],
    )
    add("direct", base)
    for k in ("raw", "slope", "whole", "margin"):
        add(k, where(masks[k]))
        if k != "margin":
            add("chosen_" + k, [choice[k]])
            add("same_" + k, [(own.replace("pulse", k) if k != "whole" else k) + "_" + tail])
    for key in ("sentences", "unprotected"):
        add(key, [key])
    for key in SOLVERS:
        if key != "coupled":
            add(key, [subj.split("__")[0] + "__" + key])
    for key, label in earlier.items():
        add("earlier_" + key, [label])
    for name in ("raw", "slope", "pulse"):
        dense = name + "8_" + tail
        thin = "thin" + name + "_" + tail
        sparse = name + "16_" + tail
        add("acquisition", [thin], dense)
        add("refit", [thin], sparse)
        add("resolution_and_fit", [sparse], dense)
    for key in ("raw", "slope", "whole"):
        add("earlier", legal, choice[key])
    return rows
