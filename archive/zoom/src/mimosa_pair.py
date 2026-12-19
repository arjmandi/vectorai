"""Whole-book inference with per-draw reselection of controls and direct probability checks."""

import numpy as np

from .azalea_compare import compare, weights
from .azalea_display import SOLVERS
from .guten import WIDTHS, check
from .mimosa_closure import NAMES, QUANTUM
from .mimosa_fit import HEADS
from .mimosa_grade import CERTS, LABELS, flags
from .mimosa_views import MASS, MODELS, PLANS, POLICIES, PRIME
from .sycamore_pair import distinct


def describe(bank):
    f = flags()
    total = bank["totals"].sum(0)
    actual = bank["probability"].sum(0)
    losses = bank["losses"].sum(0)
    n = 30 * len(bank["books"])
    rows = []
    for j, key in enumerate(POLICIES):
        row = dict(
            policy=key,
            n=n,
            direct=int(f["direct"][j]),
            ordered=int(f["ordered"][j]),
            full=int(f["full"][j]),
            primary=int(key == PRIME),
            discarded=int(losses[j, 0]),
            dropped=int(losses[j, 1]),
        )
        for i, k in enumerate(WIDTHS):
            for h, name in enumerate(LABELS):
                value = total[j, i, h]
                row[name + str(k)] = int(value) if name != "weighted" else value / QUANTUM / n
            row["forecast" + str(k)] = float(actual[j, i] / n)
        row["total"] = int(total[j, :, 0].sum())
        rows.append(row)
    certificates = []
    for j, plan in enumerate(PLANS):
        a = bank["account"][:, j].sum(0)
        z = bank["certificates"][:, j]
        proof = {
            k: int(col.max() if k == "max_gap" else col.sum())
            for k, col in zip(CERTS, z.T, strict=True)
        }
        certificates.append(dict(plan=plan, n=n, **proof, **dict(zip(MASS, a / n, strict=True))))
    return rows, certificates


def differences(bank):
    """Retained-word requirement vs. the independent solution with the very same distribution."""
    data = bank["totals"][:, :, :, 0]
    real = bank["probability"]
    weighted = bank["totals"][:, :, :, LABELS.index("weighted")] / QUANTUM
    n = 30 * len(data)
    out = []
    lookup = {key: i for i, key in enumerate(POLICIES)}
    for plan in PLANS:
        j = lookup[plan + "__independent"]
        k = lookup[plan + "__coupled"]
        for h, width in enumerate(WIDTHS):
            exact = real[:, j, h] - real[:, k, h]
            cost = weighted[:, j, h] - weighted[:, k, h]
            check(cost.min() >= -1e-10)
            realized = data[:, k, h] - data[:, j, h]
            out.append(
                dict(
                    plan=plan,
                    width=width,
                    n=n,
                    independent=int(data[:, j, h].sum()),
                    ordered=int(data[:, k, h].sum()),
                    exposure_delta=100 * realized.sum() / n,
                    objective_cost=100 * cost.sum() / n,
                    posterior_cost=100 * exact.sum() / n,
                    error_difference=100 * (realized.sum() + exact.sum()) / n,
                )
            )
    return out


def panel(test, past_labels, past, decision):
    labels = list(POLICIES)
    own = test["totals"][:, :, :, 0]
    check(own.shape == (60, len(labels), 3) and past.shape == (60, len(past_labels), 3))
    check(decision["policy"] == PRIME)
    before = [k for k in past_labels if not k.endswith(".unprotected")]
    names = [*labels, *past_labels]
    index = {k: i for i, k in enumerate(names)}
    check(len(index) == len(names))
    data = np.concatenate([own, past], axis=1)
    f = flags()
    w = weights(60)
    out = []

    def pool(mask):
        return [s for s, ok in zip(labels, mask, strict=True) if ok]

    def add(key, rivals, subject=PRIME):
        check(subject not in rivals and len(rivals) == len(set(rivals)) > 0)
        X = data[:, [index[k] for k in rivals]]
        keep = distinct(X)
        records = compare(
            w, key, subject, own[:, index[subject]], [rivals[j] for j in keep], X[:, keep]
        )
        for r in records:
            r["unique"] = len(keep)
            r["methods"] = len(rivals)
            r["primary"] = int(subject == PRIME and key in ("combined", "same_independent"))
            r["positive_lower"] = int(r["lo"] > 0)
            r["sim_positive"] = int(r["sim_lo"] > 0)
        out.extend(records)

    direct = pool(f["direct"])
    base = PRIME.rsplit("__", 1)[0]
    add("combined", before + direct)
    add("same_independent", [base + "__independent"])
    add("all_other", before + [k for k in labels if k != PRIME])
    add("unrestricted", [k for k in names if k != PRIME])
    add("earlier", before)
    add("direct", direct)
    add("direct_ordered", pool(f["direct"] & f["ordered"]))
    add("direct_sentences", pool(f["direct"] & f["full"]))
    add("same_design", pool(f["direct"] & f["full"] & f["complete"] & f["coupled"] & f["aligned"]))
    add("development_direct", [decision["direct"]])
    add("development_variant", before + direct, decision["alternative"])
    add("development_direct_vs_earlier", before, decision["direct"])
    for kind in ("aligned", "raw"):
        for mode in HEADS:
            item = f"{kind}_{mode}_sentences_all__coupled"
            if item != PRIME:
                add("aligned_vs_" + kind + "_" + mode, [item])
    for h in HEADS:
        matched = h + "_sentences_all__coupled"
        add("teaching_" + h, ["raw_" + matched], "aligned_" + matched)
    for name in NAMES:
        subject = "aligned_transport_" + name + "__coupled"
        if subject != PRIME:
            add("resolution_" + name, [subject])
    for s in SOLVERS[1:-1]:
        add("same_" + s, [base + "__" + s])
    for model in MODELS:
        for scope in ("sentences", "guard"):
            head = f"{model}_{scope}_"
            for k in ("first16", "first1024"):
                add("integrate_" + k, [head + k + "__coupled"], head + "all__coupled")
    return out
