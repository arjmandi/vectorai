"""Group and account for work after the policy has run. No selection is performed."""

from fractions import Fraction

import numpy as np

from .beacon import require
from .beacon_field import POWERS
from .beacon_stats import QUALITY
from .crossing import DEPTH
from .menu_bound import SCALE, amount
from .trail import verify_trace

PARTITIONS = {
    "five": ("missing", "both_early", "retrieval_late", "priority_late", "both_late"),
    "two": ("missing", "present"),
}


def fixed(articles, panel):
    entries = []
    norm = None
    for name in DEPTH:
        group = [a for a in articles[name] if a["panel"] == panel]
        ids = [(r["article"], r["n"], r["n_late"], r["n_hard"]) for r in group]
        if norm is None:
            norm = ids
        require(norm == ids and len(ids) == len(set(z[0] for z in ids)) > 0, "Pairing")
        entries.append(
            [
                int(sum(a["reads"] for a in group)) * SCALE,
                *[-sum(amount(float(a[k])) for a in group) for k in QUALITY],
            ]
        )
    counts = [int(sum(z[k] for z in norm)) for k in (1, 1, 2, 3)]
    return dict(denom=counts, names=list(DEPTH), entries=entries)


def categories(source, flags):
    keep = source.any(1)
    late, hard = flags[:, 2:].T
    require(not np.any(~keep & (late | hard)), "Missing source marked late")
    i = keep.astype(int) + late + 2 * hard
    return dict(five=i, two=keep.astype(int))


def breakdown(panel, ledger, source, act):
    n = ledger.n
    row = np.arange(n)
    z = ledger.choose(act.mask)
    ordered = verify_trace(act.trace, act.mask)
    present = source.any(1)
    found = (ordered >= 0) & source[row[:, None], ordered.clip(min=0)].astype(bool)
    bought = found.any(1)
    first = found.argmax(1)
    require(np.all(bought <= present) and np.all(z["source"] <= bought), "Free address")
    single = ledger.f1[:, POWERS]
    value = single[row, source.argmax(1)] * present
    bound = np.maximum(ledger.f1[:, 0], single.max(1))
    constrained = np.maximum(ledger.f1[:, 0] * ledger.source[:, 0], value)
    require(
        np.array_equal(ledger.f1.max(1), bound)
        and np.array_equal((ledger.f1 * ledger.source).max(1), constrained),
        "Wrong ceiling",
    )
    metrics = dict(
        present=present,
        paid_source=bought,
        chosen_source=z["source"],
        teacher_source=ledger.source[:, -1],
        reads=z["reads"],
        tokens=z["tokens"],
        one=z["reads"] == 1,
        all_eight=z["reads"] == 8,
        before=first * bought,
        after=(z["reads"] - first - 1) * bought,
        unsuccessful=z["reads"] * ~bought,
        correct_source_f1=value,
        oracle_f1=bound,
        grounded_ceiling=constrained,
        teacher_f1=ledger.f1[:, -1],
        adaptive_f1=z["f1"],
        teacher_match=z["equal"],
        changed=np.abs(z["f1_delta"]) > 0,
        better=z["f1_delta"] > 0,
        worse=z["f1_delta"] < 0,
    )
    require(
        np.array_equal(
            z["reads"], metrics["before"] + metrics["after"] + bought + metrics["unsuccessful"]
        ),
        "Nonadditive reads",
    )
    answer = []
    for key, ids in categories(source, ledger.flags).items():
        for j, group in enumerate(PARTITIONS[key]):
            mask = ids == j
            if not np.any(mask):
                raise ValueError("Empty stratum, no conditional estimate")
            answer.append(
                dict(
                    panel=panel,
                    split=key,
                    group=group,
                    n=int(mask.sum()),
                    **{k: a[mask].sum().item() for k, a in metrics.items()},
                )
            )
    return answer


def parts(p1, p2, c1, c2):
    if min(p1, p2) <= 0:
        raise ValueError("No observations")
    delta = p2 * c2 - p1 * c1
    mix = (p2 - p1) * (c2 + c1) / 2
    work = (c2 - c1) * (p1 + p2) / 2
    require(abs(delta - mix - work) < 1.0e-10, "Inconsistent shift")
    return mix, work, delta


def shifts(rows, counts):
    require(
        len(counts) == 2 and len(rows) == 2 * sum(map(len, PARTITIONS.values())), "Missing groups"
    )
    out = []
    for split, names in PARTITIONS.items():
        by_panel = []
        for panel, num in counts.items():
            items = {t["group"]: t for t in rows if t["split"] == split and t["panel"] == panel}
            require(
                set(items) == set(names) and sum(int(v["n"]) for v in items.values()) == num,
                "Wrong denominator",
            )
            by_panel.append(items)
        for group in names:

            def read(panel, items, key=group):
                a = items[key]
                m, r = int(a["n"]), int(a["reads"])
                require(
                    m > 0
                    and r
                    == sum(int(a[k]) for k in ("before", "after", "paid_source", "unsuccessful"))
                    and 0
                    <= int(a["chosen_source"])
                    <= int(a["paid_source"])
                    <= int(a["present"])
                    <= m,
                    "Missing work or source",
                )
                return Fraction(m, counts[panel]), Fraction(r, m)

            (p1, c1), (p2, c2) = [read(k, y) for k, y in zip(counts, by_panel, strict=True)]
            mix, work, delta = parts(p1, p2, c1, c2)
            require(mix + work == delta, "Inexact total")
            out.append(
                dict(
                    split=split,
                    group=group,
                    p1=float(p1),
                    p2=float(p2),
                    c1=float(c1),
                    c2=float(c2),
                    prevalence=float(mix),
                    conditional=float(work),
                    total=float(delta),
                )
            )
    return out
