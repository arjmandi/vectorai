"""Schedule the identical retained positions and certify their grouping cost, without labels."""

import sys
from hashlib import sha256

import numpy as np

from src.pine_data import Book, chunks, receipt
from src.poplar import RATES, layout
from src.rowan import check
from src.sequoia import ALIGN, BATCH, LEVELS, Stage, bound, sorted_bound
from src.velocity_store import check_seals

from .common import write


def ledger(stage):
    book = Book.load(stage)
    d = book.data
    counts = {f: np.zeros((len(d.ask), 3), dtype=np.int64) for f in RATES}
    pos = {f: sha256() for f in RATES}
    check(len(d.ask) == 2048)
    for ix in chunks(d.lengths):
        p = d.batch(ix)
        forecast = book.inputs(ix, p)
        for f in RATES:
            plan = layout(p, forecast, "heat", f)
            counts[f][ix] = np.column_stack((p.bill, plan.first.sum(1), plan.final.sum(1)))
            for mat in (ix, plan.early, plan.first, plan.late, plan.final):
                pos[f].update(np.asarray(mat, dtype="<u4").tobytes())
    return counts, {k: h.hexdigest() for k, h in pos.items()}


def profiles(v, flat, align):
    return [Stage(v[:, t : t + 2], t, align, flat) for t in (0, 1)]


def full(v, flat, align, b):
    order = np.argsort(v[:, 0], kind="stable")
    control = profiles(np.repeat(v[:, :1], 3, axis=1), flat, align)
    return sum(s.work(order, b) for s in control), sum(s.ideal for s in control)


def trial(stage, f, v, flat, align, b, signature):
    base = np.argsort(v[:, 0], kind="stable")
    header = dict(stage=stage, rate=f, format="flat" if flat else "rectangle", align=align, batch=b)
    cost0, ideal_full = full(v, flat, align, b)
    acc = {}
    proof = []
    numerator = ideal = changed = 0
    views = []
    schedules = {}
    deep = b == 32 and align == 8 and f == 0.4375
    for s in profiles(v, flat, align):
        orders, fees, count = s.candidates(base, b)
        levels = LEVELS if deep else (1, 4)
        lower = 0
        for q in levels:
            c = bound(s, b, q)
            check(lower <= c["upper_lp"] and c["lower"] <= fees["repair"])
            lower = max(lower, c["lower"])
            check(
                s.ideal <= lower and c["upper_lp"] - c["lower"] <= max(128, 1.0e-6 * fees["repair"])
            )
            proof.append(dict(**header, depth=s.t, **c, best_bound=lower))
        # One scalar projection covering the whole vector is a separate valid bound.
        scalar = int(sorted_bound(s.vectors.sum(1), b)) + s.constant
        lower = max(lower, scalar)
        check(lower <= min(fees.values()))
        views.append(
            dict(
                **header,
                depth=s.t,
                **fees,
                ideal=s.ideal,
                lower=lower,
                all_terms=scalar,
                exchanges=count,
            )
        )
        for k, r in fees.items():
            acc[k] = acc.get(k, 0) + r
            schedules.setdefault(k, []).append(orders[k])
        changed += count
        numerator += lower
        ideal += s.ideal
    check(numerator <= min(acc.values()) == acc["repair"] and numerator >= ideal)
    aa, bb = schedules["repair"]
    # Reordering at the intermediate cut has a well-defined inverse.
    link = np.empty(len(v), np.int64)
    link[aa] = np.arange(len(v))
    check(np.array_equal(aa[link[bb]], bb))
    incoming = v[aa, 1]
    check(np.array_equal(incoming[link[bb]], v[bb, 1]))
    checksum = sha256(np.stack([aa, bb]).astype("<u4").tobytes()).hexdigest()
    result = dict(
        **header,
        n=len(v),
        full=cost0,
        full_ideal=ideal_full,
        ideal=ideal,
        lower=numerator,
        **acc,
        exchanges=changed,
        gap=acc["repair"] / numerator - 1,
        ratio=acc["repair"] / cost0,
        unrounded=acc["repair"] / ideal_full,
        efficient=int(acc["repair"] * 2 <= cost0),
        certain_no=int(numerator * 2 > cost0),
        real_rows=int(v[:, 1].sum()),
        row_bytes=int(v[:, 1].sum()) * 384 * 2,
        changed=int((aa != bb).sum()),
        order=checksum,
        positions=signature,
    )
    return result, views, proof


def record(stage):
    counts, signatures = ledger(stage)
    reference = {
        float(r["rate"]): r
        for r in receipt("poplar_summary")
        if r["stage"] == stage
        and r["reader"] == "adapted"
        and r["selector"] == "heat"
        and r["mode"] == "both"
    }
    out = []
    for f, t in counts.items():
        old = reference[f]
        for flat in (False, True):
            for align in ALIGN:
                for b in BATCH:
                    result, views, proof = trial(stage, f, t, flat, align, b, signatures[f])
                    check(
                        int(old["mac"]) == result["ideal"]
                        and int(old["full"]) == result["full_ideal"]
                    )
                    if not flat and b == 32 and align == 8:
                        check(
                            int(old["padded_mac"]) == result["same"]
                            and int(old["padded_full"]) == result["full"]
                        )
                    if b == 32 and align == 8 and f == 0.4375:
                        print(
                            stage,
                            f,
                            flat,
                            result["ratio"],
                            result["unrounded"],
                            result["gap"],
                            flush=True,
                        )
                    out.append(([result], views, proof))
    return out


def main(checking):
    check_seals(
        "SEQUOIA-PLAN",
        "SEQUOIA-CORE",
        "SEQUOIA-CODE",
        "POPLAR-CORE",
        "POPLAR-SCORES",
        "PINE-INDEX-TUNE",
        "MAPLE-OFFERS",
    )
    values = [row for stage in ("tune", "check") for row in record(stage)]
    for j, key in enumerate(("summary", "stages", "proof")):
        name = "sequoia_" + key
        rows = [r for v in values for r in v[j]]
        if checking:
            check(receipt(name) == [{k: str(v) for k, v in r.items()} for r in rows])
        else:
            write(name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main({"verify": True, "export": False}[sys.argv[1]])
