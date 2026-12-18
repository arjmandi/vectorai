"""Whole-book comparisons with exact coalescing of identical bootstrap series."""

import numpy as np

from .azalea_compare import compare, weights
from .azalea_display import SOLVERS
from .guten import check
from .sycamore_display import NAMES, UNSEEN
from .sycamore_grade import flags


def distinct(x):
    # A policy is coalesced only if all three totals match on every book.
    check(x.ndim == 3 and x.shape[2] == 3 and x.min() >= 0 and x.max() <= 30)
    check(np.array_equal(x, np.rint(x)))
    trace = x.astype("u1").transpose(1, 0, 2).reshape(x.shape[1], -1)
    _, keep, back = np.unique(trace, axis=0, return_index=True, return_inverse=True)
    check(np.array_equal(trace[keep][back.ravel()], trace))
    return np.sort(keep)


def panel(test, old_names, old, decision):
    names = tuple(test["names"].tolist())
    f = flags(names)
    subject = decision["policy"]
    w = weights(60)
    past = np.array([not k.endswith(".unprotected") for k in old_names])
    before = [k for k, ok in zip(old_names, past, strict=True) if ok]
    check(
        old.shape == (60, len(old_names), 3) and np.isfinite(old).all() and len(old_names) == 22099
    )
    data = test["totals"][..., 0]
    labels = [*names, *old_names]
    lookup = {k: j for j, k in enumerate(labels)}
    check(len(labels) == len(lookup))
    all_ = np.concatenate([data, old], axis=1)
    out = []

    def pool(mask):
        return [k for k, x in zip(names, mask, strict=True) if x]

    def add(label, rivals, chosen=subject):
        check(chosen not in rivals and len(rivals) > 0 and len(rivals) == len(set(rivals)))
        scores = all_[:, [lookup[k] for k in rivals]]
        keep = distinct(scores)
        records = compare(
            w, label, chosen, data[:, lookup[chosen]], [rivals[j] for j in keep], scores[:, keep]
        )
        for r in records:
            r["unique"] = len(keep)
            r["methods"] = len(rivals)
            r["primary"] = int(label == "combined" and chosen == subject)
            r["positive_lower"] = int(r["lo"] > 0)
            r["sim_positive"] = int(r["sim_lo"] > 0)
        out.extend(records)

    direct = pool(f["direct"])
    others = [k for k in NAMES if k != subject]
    add("combined", before + direct)
    add("earlier", before)
    add("all_other", before + others)
    add("unrestricted", [*old_names, *others, UNSEEN])
    add("direct", direct)
    add("ordered_direct", pool(f["ordered"] & f["direct"]))
    add("full_direct", pool(f["full"] & f["direct"]))
    add("full_ordered_direct", pool(f["full"] & f["direct"] & f["ordered"]))
    add("full_other", [k for k in pool(f["full"]) if k != subject])
    add("literal", pool(f["literal"]))
    add("matched_direct", pool(f["full"] & f["copy"] & f["direct"]))
    add("selected_direct", [decision["direct"]])
    add("selected_guard", [decision["guard"]])
    add("unprotected", [UNSEEN])
    add("combined_guard", before + direct, decision["guard"])
    add("direct_over_earlier", before, decision["direct"])
    for t in ("copy", "prefix", "first"):
        add(t + "_direct", pool(f[t] & f["direct"]))
    stem = subject.split("__")[0]
    scope, mode, head, power, mix = stem.split("_")
    check(scope == "sentences" and mode == "copy")

    def name(a=scope, m=mode, h=head, p=power, t=mix, solver="coupled"):
        return "_".join((a, m, h, p, t)) + "__" + solver

    for k in SOLVERS:
        if k != "coupled":
            add("solver_" + k, [name(solver=k)])
    for k in ("exact", "near", "separate", "field", "gentle"):
        if k != head:
            add("loss_" + k, [name(h=k)])
    add("protection", [name(a="guard")])
    for h in (head, "exact"):
        add("opening_depth", [name(m="first", h=h)], name(m="prefix", h=h))
        add("stopping", [name(m="prefix", h=h)], name(h=h))
        add("whole_acquisition", [name(m="first", h=h)], name(h=h))
    no = "0" if mix == "50" else "50"
    other = "65" if power == "100" else "100"
    add("mixture", [name(t=no)])
    add("temperature", [name(p=other)])
    return out
