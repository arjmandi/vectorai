"""Cross-check public bills, exact certificates and corrected deliveries without raw responses."""

import sys
from collections import defaultdict

from src.beacon import require
from src.conduit_policy import MAIN
from src.release import STUDIES, pace
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .reader_replay import compare, records

STAMP = ("mask_sha", "order_sha", "answer_sha")
CHARGES = ("tokens", "padded", "batches")
EXTRA = ("rounds", "below32", "displaced", "different", "changed", "lower", "upper", "max_extra")


def account(panel, method, direct, corrected, waves, origin):
    n = int(origin["n"])
    left = n
    earlier = []
    repair = []
    for i, r in enumerate(waves):
        m = int(r["count"])
        require(
            int(r["step"]) == i + 1
            and int(r["left"]) == left
            and 0 < m <= n
            and int(r["correction"]) == int(left == 0)
            and float(r["threshold"]) > 0
            and int(r["batches"]) == (m + 31) // 32
            and m <= int(r["tokens"]) <= int(r["padded"]) <= 384 * m
            and int(r["squared"]) * m >= int(r["padded"]) ** 2,
            "Invalid wave",
        )
        if left:
            if method in ("bound", "length"):
                require(
                    float(r["threshold"]) >= float(r["bound"]) > 0 and m >= (left + 7) // 8,
                    "Incorrect guaranteed release",
                )
            else:
                require(m == pace(method, left, i), "Incorrect release rate")
            earlier.append(r)
            left -= m
        else:
            require(not repair or m <= int(repair[-1]["count"]), "Expanding correction")
            repair.append(r)

    def cost(rows, key):
        return sum(int(r[key]) for r in rows)

    a, b = direct, corrected
    lo, miss, hi, extra = [int(a[k]) for k in ("lower", "displaced", "upper", "max_extra")]
    paid = int(b["extra"])
    require(
        n == int(a["n"]) == int(b["n"]) == int(a["reads"])
        and left == 0
        and len(earlier) == int(a["rounds"]) == int(b["initial"])
        and len(repair) <= 7
        and len(waves) == int(b["rounds"])
        and cost(repair, "count") == paid
        and int(b["calls"]) == n + paid
        and int(a["largest"]) == max(int(r["count"]) for r in earlier)
        and int(a["below32"]) == sum(int(r["count"]) for r in earlier if int(r["count"]) < 32)
        and all(int(a[k]) == cost(earlier, k) and int(b[k]) == cost(waves, k) for k in CHARGES)
        and int(a["squared"]) == cost(earlier, "squared")
        and int(b["tokens"]) == int(origin["tokens"]) + int(b["discarded"])
        and int(b["discarded"]) >= paid
        and all(origin[h] == b[h] for h in STAMP),
        "Incorrect full bill",
    )
    require(
        lo == (int(repair[0]["count"]) if repair else 0)
        and 0 <= lo <= miss <= hi
        and miss <= paid <= extra <= 7 * lo
        and 0 <= int(a["changed"]) <= int(a["different"]) <= 2 * miss
        and int(a["certified"]) == int(lo == 0) == int(paid == 0) == int(miss == 0)
        and (not lo or method not in ("length", "bound"))
        and (lo or all(origin[h] == a[h] for h in STAMP))
        and (int(a["changed"]) == 0) == (a["answer_sha"] == b["answer_sha"])
        and (int(a["different"]) == 0) == (a["mask_sha"] == b["mask_sha"])
        and a["confirming"] == b["confirming"]
        and abs(
            float(b["total"]) - float(a["seconds"]) - float(b["confirming"]) - float(b["finishing"])
        )
        < 1e-10,
        "Inconsistent outcome",
    )
    return dict(
        panel=panel,
        method=method,
        n=n,
        certified=int(not lo),
        **{k: int(a[k]) for k in (*EXTRA, *CHARGES, "squared")},
        complete=int(b["rounds"]),
        extra=paid,
        calls=n + paid,
        full_tokens=int(b["tokens"]),
        full_padded=int(b["padded"]),
        full_batches=int(b["batches"]),
        discarded=int(b["discarded"]),
        elapsed=float(a["seconds"]),
        total=float(b["total"]),
    )


def evaluate(prefix, stem, panels):
    baseline = {r["panel"]: r for r in records(stem + "_actions") if r["method"] == MAIN}
    rows, repairs, waves, bounds = (
        records(prefix + k) for k in ("schedule", "repair", "waves", "bounds")
    )
    group = defaultdict(list)
    for r in waves:
        group[r["panel"], r["mode"]].append(r)
    require(
        list(group) == [(p, k) for p in panels for k in STUDIES]
        and len(rows) == len(repairs) == len(group),
        "Incorrect studies",
    )
    require(
        [(r["panel"], int(r["depth"])) for r in bounds]
        == [(p, d) for p in panels for d in range(8)],
        "Missing audit",
    )
    for r in bounds:
        n = int(baseline[r["panel"]]["n"])
        require(
            int(r["positions"]) == n * (8 - int(r["depth"]))
            and 0 <= int(r["lower"]) <= int(r["positions"]) - n
            and n <= int(r["tight"]) <= int(r["positions"])
            and float(r["max_violation"]) == 0,
            "Invalid bound",
        )
    values = defaultdict(list)
    for a, b, (p, k) in zip(rows, repairs, group, strict=True):
        require(
            p == a["panel"] == b["panel"] and k == a["method"] == b["method"],
            "Unpaired measurements",
        )
        values[k].append(account(p, k, a, b, group[p, k], baseline[p]))
    out = []
    sections = {"all": tuple(panels)}
    if stem == "conduit":
        sections["original"] = ("part1", "part2", "part3")
    for section, parts in sections.items():
        initial = None
        for k, items in values.items():
            batch = [r for r in items if r["panel"] in parts]
            totals = {
                field: sum(r[field] for r in batch)
                for field in items[0]
                if field not in ("panel", "method")
            }
            if initial is None:
                initial = totals
            out.append(
                dict(
                    panel=section,
                    method=k,
                    queues=len(batch),
                    **totals,
                    round_ratio=initial["rounds"] / totals["rounds"],
                    complete_ratio=initial["rounds"] / totals["complete"],
                    host_ratio=initial["total"] / totals["total"],
                    calls_ratio=initial["calls"] / totals["calls"],
                    padded_ratio=initial["padded"] / totals["full_padded"],
                )
            )
    return out


def main(shift, export):
    check_seals("RELEASE-CODE", "RELEASE-PLAN", "RELEASE-ANALYSIS")
    if shift:
        from src.squadshifts import PANELS as panels

        check_seals("RELEASE-SHIFT", "SQUADSHIFTS-SERVICE")
        prefix, stem = "release_shift_", "squadshifts"
    else:
        check_seals("RELEASE-RESULTS", "CONDUIT-SERVICE")
        panels = tuple(PANELS)
        prefix, stem = "release_", "conduit"
    rows = evaluate(prefix, stem, panels)
    if export:
        write(prefix + "summary", rows)
    print("verified", prefix, compare(records(prefix + "summary"), rows), "aggregates")


if __name__ == "__main__":
    require(
        sys.argv[1:] in ([], ["shift"], ["export"], ["shift", "export"]), "Usage: [shift] [export]"
    )
    main("shift" in sys.argv[1:], "export" in sys.argv[1:])
