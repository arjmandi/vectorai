"""Verify every reply and timing repetition. Include each model's nearest eligible alternative."""

from statistics import median

import numpy as np

from src.clerk import PASSES, methods, sequence, validate
from src.edge_data import digest
from src.enumeration_addresses import Surface, unpack
from src.enumeration_metrics import measure, paired, stats
from src.graft import work
from src.pupil_data import queries
from src.rungs_policy import groups as split
from src.rungs_signals import order
from src.tally_choice import LEVELS
from src.tally_grade import expansion, levels
from src.tally_io import identity
from src.vertex_study import verify

from .clerk_read import config, path
from .common import write
from .graft_display import displays
from .graft_fit import purchases
from .pupil_display import displays as distilled
from .pupil_display import label
from .referral_grade import truth
from .tally_display import replies

BASE = "teacher12"
SEED = 184673


def original(data):
    _, paid, _, _ = purchases(data)
    saved = displays(data)
    big = replies(data)
    students, _ = distilled(data)
    early = ("short", "center", "wide")
    out = {}
    for name, p in methods().items():
        mask = np.zeros(len(data), bool)
        if p.old:
            if p.both:
                mask = paid[512, p.budget, p.family] if p.adaptive else ~mask
            a = {}
            for level, k in zip(LEVELS, early, strict=True):
                a[level] = [saved[("fused_" if v else "small_") + k][i] for i, v in enumerate(mask)]
        else:
            d = "count" + str(p.depth)
            a = levels(d, big) if p.teacher else levels(label(p.family, d), students)
        out[name] = (a, mask)
    return out


def load(row, data, rank, bill):
    method = row["mode"]
    p = methods()[method]
    file = path(int(row["rep"]), method).with_suffix(".npz")
    if row["sha256"] != digest(file):
        raise ValueError("Check timed file")
    with np.load(file) as t:
        if str(t["ids"]) != identity(data) or not np.array_equal(t["ordered"], rank):
            raise ValueError("Different requests")
        used = t["selected"]
        if used.dtype != bool or used.shape != (len(data),) or used.sum() != int(row["upgrades"]):
            raise ValueError("Wrong number of upgrades")
        ans = {k: unpack(t[k + "_ptr"], t[k + "_flat"], len(data)) for k in LEVELS}
    count = sum(
        validate(r.x, parts) for r, *parts in zip(data, *(ans[k] for k in LEVELS), strict=True)
    )
    if count != int(row["output"]):
        raise ArithmeticError("Wrong display count")
    if p.both:
        if p.adaptive:
            for ids in split(rank, 512):
                fixed = int(bill[ids, 0].sum())
                cap = int(bill[ids, 1].sum()) * p.budget // 1000
                paid = int(bill[ids, 1] @ used[ids])
                if fixed + paid > cap:
                    raise ArithmeticError("Overspent queue")
        elif not used.all():
            raise ArithmeticError("Incomplete pairing")
        charge = int(bill[:, 0].sum() + bill[used, 1].sum())
        tokens = int(bill[:, 2].sum() + bill[used, 3].sum())
    else:
        if used.any():
            raise ArithmeticError("Unexpected upgrade")
        col = int(p.teacher)
        charge = int(bill[:, col].sum()) * p.depth // 12
        tokens = int(bill[:, 2 + col].sum())
    if (
        charge != int(row["operations"])
        or tokens != int(row["tokens"])
        or tokens > int(row["padded"])
    ):
        raise ArithmeticError("Inconsistent neural bill")
    return ans, used


def changes(surfaces, earlier, later):
    a, m = earlier
    b, n = later
    ret = {}
    for level in LEVELS:
        g = sum(x != y for x, y in zip(a[level], b[level], strict=True))
        h = sum(
            s.names(x).keys() != s.names(y).keys()
            for s, x, y in zip(surfaces, a[level], b[level], strict=True)
            if x != y
        )
        ret[level + "_spans"] = g
        ret[level + "_sets"] = h
    return dict(buys=np.sum(m != n), **ret)


def summarize(records, numbers, cost, effects):
    """Use first accuracy and all timing passes, as specified."""
    fields = (
        "wall",
        "total",
        "setup",
        "encode",
        "first",
        "priority",
        "second",
        "decision",
        "pack",
        "tokens",
        "padded",
        "operations",
        "upgrades",
        "peak",
        "rss",
    )
    all_times = {k: [float(r["total"]) for r in v] for k, v in records.items()}
    fast = {k: median(v) for k, v in all_times.items()}
    fees = {r["mode"]: r for r in effects}
    grades = {k: [stats(s)["em_f1"] for s in v] for k, v in numbers.items()}
    qualifies = [k for k, v in grades.items() if v[0] >= grades[BASE][0] - 0.01]
    output = []
    for k, v in records.items():
        valid = [z for z in qualifies if z != k]
        near = min(valid, key=fast.__getitem__) if valid else ""
        slow = max(all_times[k])
        worst = min((min(all_times[z]) for z in valid), default=0.0) / slow
        med = {name: median([float(r[name]) for r in v]) for name in fields}
        top = fees[k]["low"] if k != BASE else 0.0
        output.append(
            dict(
                mode=k,
                **med,
                fastest=min(all_times[k]),
                slowest=slow,
                em_f1=grades[k][0],
                min_f1=min(grades[k]),
                max_f1=max(grades[k]),
                work=med["operations"] / cost,
                eligible=int(k in qualifies),
                lower=top,
                retained=int(top > -0.01),
                vs_full=fast[BASE] / fast[k],
                nearest=near,
                vs_near=fast[near] / fast[k] if near else 0.0,
                strict=worst,
                passes=int(top > -0.01 and worst >= 2.0),
            )
        )
    return output


def main():
    for k in ("CLERK-TIME", "CLERK-GRADE-CODE", "CLERK-CHECK", "CLERK-PLAN", "CLERK-CODE"):
        verify(k + ".sha256")
    data = queries("valid")
    rank = order(data)
    bill = np.asarray([work(r.x) for r in data], np.int64)
    before = original(data)
    gold, group, masks = truth(data)
    surfaces = [Surface.from_request(r.x) for r in data]
    jobs = config("clerk_time")
    if [(int(r["rep"]), int(r["position"]), r["mode"]) for r in jobs] != list(sequence()):
        raise ArithmeticError("Job order differs")
    receipts = {name: [] for name in methods()}
    values = {name: [] for name in methods()}
    first = {}
    compare = []
    scores = []
    zoom = []
    for r in jobs:
        name = r["mode"]
        rep = int(r["rep"])
        ans, selected = load(r, data, rank, bill)
        if rep == 1:
            first[name] = (ans, selected)
        for ref, other in (("rep1", first[name]), ("replay", before[name])):
            compare.append(
                dict(mode=name, rep=rep, reference=ref, **changes(surfaces, other, (ans, selected)))
            )
        receipts[name].append(r)
        for k in LEVELS:
            v = np.array([measure(s, g, y) for s, g, y in zip(surfaces, gold, ans[k], strict=True)])
            for region, mask in masks.items():
                scores.append(dict(mode=name, rep=rep, level=k, scope=region, **stats(v[mask])))
            if k == "center":
                values[name].append(v)
        for a, b in zip(LEVELS[:-1], LEVELS[1:], strict=True):
            diff = expansion(surfaces, gold, ans[a], ans[b])
            if diff["unstable"]:
                raise ArithmeticError("Changed quotation")
            zoom.append(dict(mode=name, rep=rep, a=a, b=b, **diff))
    if any(len(v) != len(PASSES) for v in values.values()):
        raise ValueError("Missing repetitions")
    effects = [
        dict(
            mode=k,
            reference=BASE,
            **paired(v[0], values[BASE][0], group, family=len(values) - 1, seed=SEED),
        )
        for k, v in values.items()
        if k != BASE
    ]
    out = summarize(receipts, values, int(bill[:, 1].sum()), effects)
    write("clerk_scores", scores)
    write("clerk_effects", effects)
    write("clerk_changes", compare)
    write("clerk_zoom", zoom)
    write("clerk_summary", out)
    print("verified", len(jobs), len(scores), flush=True)


if __name__ == "__main__":
    main()
