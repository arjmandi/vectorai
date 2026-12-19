"""Exact moving benchmark comparison for two recorded reader menus."""

import csv
import gzip
import json

import numpy as np

from src.courier_contract import BLOCK, JOBS
from src.courier_stats import EVAL
from src.data import CACHE, OUT, RESULTS
from src.edge_data import digest
from src.menu_bound import BASE, SCALE, amount, encode, matrix, require, validate
from src.menu_search import solve
from src.union_bound import problems, verify
from src.vertex_study import verify as sealed

from .common import write
from .courier_grade import grades, registry
from .menu_experiment import load, metric
from .recovery_panels import read, workload


def rows(stem):
    with (RESULTS / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def charge(rec, *keys):
    return sum(amount(float(rec[k] or 0)) for k in keys)


def exact(scores):
    """Integer sums for four grade columns on each consecutive work block."""
    return [
        [sum(map(metric, x)) for x in scores[j : j + BLOCK].T] for j in range(0, len(scores), BLOCK)
    ]


def group(v, data, ids):
    pool, order = v[:, 0], v[:, 1]
    good = pool == data.labels[ids, None]
    return good[:, 3:].any(1), np.take_along_axis(good, order, axis=1)[:, 3:].any(1)


def panel(job, data, names, prior, audit):
    sealed("COURIER-" + job.upper() + ".sha256")
    path = CACHE / "courier" / f"{job}.npz"
    stem = "courier_" + job
    require(digest(path) == rows(stem + "_run")[0]["sha256"], "Changed responses")
    old = load(job, data, prior["methods"])
    require(prior["panels"][job] == old, "Earlier run differs from certificate")
    ids = workload(data)[:10000]
    with np.load(RESULTS / f"recovery_live_{job}.npz") as f:
        ref, prev = f[BASE], f["proposals"]
    require(np.array_equal(ref[:, 0], ids), "Bad alignment")
    c = {r["category"]: charge(r, "build", "reopen") for r in rows(stem + "_setup")}
    fees = [c["direct" if k == BASE else "single"] for k in names]
    events = {(r["method"], int(r["block"])): r for r in rows(stem + "_blocks")}
    blocks = [[] for _ in old["blocks"]]
    with np.load(path) as a:
        require(np.array_equal(ids, a["questions"]), "Mismatched IDs")
        props = a["proposals"]
        late, hard = group(props, data, ids)
        before = group(prev, data, ids)
        require(
            np.array_equal(late, before[0]) and np.array_equal(hard, before[1]), "Group changed"
        )
        denom = [len(ids), len(ids), int(late.sum()), int(hard.sum())]
        require(denom == old["denom"], "Mismatched denominators")
        base = a[BASE]

        def measure(k):
            return grades(data, ids, a[k], base, props[:, 0], late, hard)[:, :4]

        current = measure(BASE)
        anchor = exact(current)
        earlier = exact(np.column_stack([ref[:, 5], ref[:, 6], late * ref[:, 5], hard * ref[:, 5]]))
        audit.append(
            dict(
                panel=job,
                n=len(ids),
                late=int(late.sum()),
                hard=int(hard.sum()),
                proposal_changes=int((props[:, 0] != prev[:, 0]).any(1).sum()),
                reorder_changes=int((props[:, 1] != prev[:, 1]).any(1).sum()),
                f1_changes=int((ref[:, 5] != current[:, 0]).sum()),
                hit_changes=int((ref[:, 6] != current[:, 1]).sum()),
                source_changes=int((ref[:, 1] != base[:, 0]).sum()),
                late_changes=int((late != before[0]).sum()),
                hard_changes=int((hard != before[1]).sum()),
            )
        )
        for k in names:
            scores = anchor if k == BASE else exact(measure(k))
            for j, (block, y, z) in enumerate(zip(blocks, anchor, scores, strict=True)):
                row = events[k, j]
                require(int(row["n"]) == min(BLOCK, len(ids) - BLOCK * j), "Wrong block")
                block.append(
                    [
                        charge(row, "seconds"),
                        charge(row, "time_reader", "time_probe"),
                        charge(row, "time_decision", "time_prediction"),
                        *(u - v for u, v in zip(y, z, strict=True)),
                    ]
                )
    sample = dict(setup=fees, blocks=blocks, denom=denom)
    validate(sample, names)
    summary = {r["method"]: r for r in rows("courier_scores") if r["panel"] == job}
    for k, v in zip(names, matrix([sample], "mix", "protected").blocks[0], strict=True):
        require(abs(v[0] / SCALE - float(summary[k]["seconds"])) < 2e-10, "Bad time")
        for x, h, d in zip(v[1:], EVAL, denom, strict=True):
            require(
                abs(x / SCALE / d - float(summary[BASE][h]) + float(summary[k][h])) < 1e-10,
                "Bad score",
            )
    for block, entries, x, y in zip(blocks, old["blocks"], anchor, earlier, strict=True):
        for v in entries:
            block.append([*v[:3], *(z + u - w for z, u, w in zip(v[3:], x, y, strict=True))])
    fees.extend(old["setup"])
    print("verified", audit[-1], flush=True)
    return sample


def run():
    sealed("FRONTIER-RESULTS.sha256")
    sealed("COURIER-RESULTS.sha256")
    names = registry()[0]
    with gzip.open(OUT / "reader-frontier.json.gz", "rt") as f:
        prior = json.load(f)
    require(
        len(names) == 14 and len(prior["methods"]) == 33 and prior["scale"] == SCALE, "Wrong menu"
    )
    audit = []
    methods = [*names, *("prior_" + x for x in prior["methods"])]
    panels = [panel(job, data, names, prior, audit) for job, data in read()]
    require(tuple(v["panel"] for v in audit) == JOBS, "Wrong order")
    proofs, details = [], []
    record = dict(
        version=1, scale=SCALE, current=len(names), methods=methods, panels=panels, proofs=proofs
    )
    cache = {}
    for key, task, best, ids, n in problems(record):
        *mode, r = key
        unit = SCALE * r.denominator
        checked, weights, prices = solve(task, reference=names.index(BASE), unit=unit)
        require(checked.exact, "Need a tight dual")
        fee = checked.low / unit
        proofs.append(
            dict(
                mode=mode,
                r=encode(r),
                best=encode(best),
                ids=ids,
                fee=encode(fee),
                weights=[[[i, encode(x)] for i, x in sorted(w.items())] for w in weights],
                prices=[encode(x) for x in prices],
            )
        )
        menu, rule, scope, paid = mode
        row = dict(
            menu=menu,
            criteria=rule,
            scope=scope,
            paid=paid,
            retained=float(r),
            eligible=n,
            winner="|".join(methods[i] for i in ids),
            single_s=float(best),
            oracle_s=float(fee),
            ratio=float(best / fee),
            reaches_two=best >= 2 * fee,
            exact_ratio=str(best / fee),
        )
        details.append(row)
        cache[key] = row
    packed = gzip.compress(
        json.dumps(record, separators=(",", ":"), allow_nan=False).encode(),
        mtime=0,
        compresslevel=6,
    )
    count, limits = verify(json.loads(gzip.decompress(packed)))
    print("verified", count, "exact bounds", len(packed), "bytes", flush=True)
    maxima = []
    for mode, (top, r) in limits.items():
        row = cache[*mode, r]
        require(float(top) == row["ratio"], "Wrong table")
        maxima.append(
            dict(**row, at_zero=cache[*mode, 0]["ratio"], at_current=cache[*mode, 1]["ratio"])
        )
        print(*mode, float(top), float(r), flush=True)
    (OUT / "union-frontier.json.gz").write_bytes(packed)
    write("union_alignment", audit)
    write("union_prices", details)
    write("union_maxima", maxima)


if __name__ == "__main__":
    run()
