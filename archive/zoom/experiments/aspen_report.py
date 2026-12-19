"""Verify the document and joint compute ledger, and pair the fixed controls by article."""

import sys

import numpy as np

from src.aspen import MENU, MODES, PRIMARY, READERS, multiply
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals

from .aspen_grade import METRICS
from .common import write


def key(r):
    return r["reader"], r["selector"], float(r["rate"]), r["mode"]


def verify(stage):
    (log,) = receipt("aspen_" + stage + "_reads")
    n = int(log["questions"])
    rows = [r for r in receipt("aspen_scores") if r["stage"] == stage]
    z = {key(r): r for r in rows}
    keys = [(k, *plan) for k in READERS for plan in MENU]
    check(list(z) == keys and len(z) == len(rows))
    count = int(rows[0]["articles"])
    groups = {k: np.full((count, 1 + len(METRICS)), np.nan) for k in keys}
    for r in receipt("aspen_articles"):
        if r["stage"] == stage:
            a = groups[key(r)]
            j = int(r["article"])
            check(0 <= j < count and np.isnan(a[j]).all())
            a[j] = [float(r[k]) for k in ("n", *METRICS)]
    for k, row in z.items():
        a = groups[k]
        totals = a.sum(0)
        check(
            np.isfinite(a).all()
            and (a >= 0).all()
            and np.array_equal(a[:, 0], groups[keys[0]][:, 0])
        )
        check(int(row["n"]) == totals[0] == n and int(row["articles"]) == count)
        for j, r in enumerate(METRICS):
            check(abs(float(row[r]) - totals[1 + j] / n) < 1e-12)
        check(abs(sum(float(row[r]) for r in ("matches", "lost", "changes")) - 1.0) < 1e-12)
        if k[-1] in ("full", "masked"):
            check(float(row["restricted_match"]) == float(row["exact_logits"]) == 1)
    check(int(log["complete_bytes"]) == 18432 * int(log["pieces"]))
    check(n == 16 if stage == "pilot" else n == 1024)
    if stage == "check":
        check(int(log["reproduced"]) == 6 * len(READERS) * 2 * n)
    return z, groups, log


def contrasts(keys):
    for reader, sel, f, name in keys:
        here = (reader, sel, f, name)
        if name in ("full", "omit"):
            continue
        tests = [
            (reader, sel, f, "omit"),
            (reader, sel, f, "masked"),
            ("original", "full", 1.0, "full"),
        ]
        if name == "book12":
            tests.extend(
                [
                    ("adapted", sel, f, "omit"),
                    (reader, sel, f, "aligned"),
                    (reader, sel, f, "oracle"),
                ]
            )
            if sel == "heat" and f == 0.25:
                tests.extend([(reader, k, f, name) for k in ("matched", "uniform")])
        for before in dict.fromkeys(tests):
            if here != before:
                yield here, before


def comparison(stage, groups):
    seed = 619281 + int(stage == "check")
    rng = np.random.default_rng(seed)
    n = next(iter(groups.values()))[:, 0]
    m = len(n)
    w = rng.multinomial(m, [1 / m] * m, size=10000).astype(float)
    d = w @ n
    targets = ("f1", "source", "given", "em", "grounded", "matches", "restricted_match")
    index = [METRICS.index(k) + 1 for k in targets]
    for k, control in contrasts(groups):
        x = groups[k][:, index] - groups[control][:, index]
        deltas = x.sum(0) / n.sum()
        lo, hi = np.quantile((w @ x) / d[:, None], [0.025, 0.975], axis=0)
        core = (
            k == ("original", *PRIMARY)
            and control[1:] == ("heat", 0.25, "omit")
            and stage == "check"
        )
        yield dict(
            stage=stage,
            reader=k[0],
            selector=k[1],
            rate=k[2],
            mode=k[3],
            other=control[0],
            control=control[1],
            level=control[2],
            against=control[3],
            n=int(n.sum()),
            articles=m,
            seed=seed,
            draws=len(w),
            primary=int(core),
            **{
                key + y: a[j]
                for key, a in (("", deltas), ("lo_", lo), ("hi_", hi))
                for j, y in enumerate(targets)
            },
        )


def report(stage):
    z, g, log = verify(stage)
    pairs = list(comparison(stage, g))
    full = z["original", "full", 1.0, "full"]
    summary = []
    fees = []
    for (reader, s, f, m), r in z.items():
        p = MODES[m]
        header = dict(stage=stage, reader=reader, selector=s, rate=f, mode=m)
        blocks = p.stop - p.start
        check(blocks * 2 * int(r["n"]) == int(r["cache_layers"]))
        actual = (reader, s, f, m) == ("original", *PRIMARY)
        comparisons = [v for v in pairs if v["primary"]] if actual and stage == "check" else []
        if comparisons:
            check(len(comparisons) == 2)
        arithmetic = int(r["mac"]) / int(full["mac"])
        reuse = p.source == "book"
        needed = p.source in ("aligned", "oracle")
        limits = int(
            float(r["f1"]) >= float(full["f1"]) - 0.01
            and float(r["source"]) >= float(full["source"]) - 0.01
        )
        summary.append(
            dict(
                **r,
                primary=int(actual),
                fraction=arithmetic,
                layer_share=int(r["layers"]) / int(full["layers"]),
                pair_share=int(r["pairs"]) / int(full["pairs"]),
                padded_share=int(r["padded_mac"]) / int(full["padded_mac"]),
                quality=limits,
                under_half=int(arithmetic <= 0.5 and not needed),
                success=int(
                    bool(comparisons)
                    and limits
                    and arithmetic <= 0.5
                    and all(v["lo_f1"] > 0 for v in comparisons)
                ),
            )
        )
        # Lower bound on preparation through the last requested projection. No cached query.
        source_tokens = int(log["pieces"])
        rows = source_tokens + 3 * int(log["paragraphs"])
        writer = (multiply((p.stop - 1) * rows, 0, 0) + source_tokens * 2 * 384**2) if reuse else 0
        fees.append(
            dict(
                **header,
                source=p.source,
                extra_query_pass=int(needed),
                stored_layers=blocks if reuse else 0,
                bytes_per_piece=blocks * 1536 if reuse else 0,
                document_bytes=source_tokens * blocks * 1536 if reuse else 0,
                projected_bytes=1536 * int(r["keys"]),
                min_writer_dense=writer,
                joint=int(r["mac"]),
                full=int(full["mac"]),
                eligible=int(reuse),
            )
        )
    return summary, pairs, fees


def main(checking):
    check_seals(
        "ASPEN-PLAN",
        "ASPEN-CORE",
        "ASPEN-GRADE-CODE",
        "ASPEN-REPORT-CODE",
        "ASPEN-SCORES",
        "ASPEN-PILOT",
        "ASPEN-TUNE",
        "ASPEN-CHECK",
    )
    verify("pilot")
    results = {"aspen_" + k: [] for k in ("summary", "paired", "resources")}
    for stage in ("tune", "check"):
        for collection, data in zip(results.values(), report(stage), strict=True):
            collection.extend(data)
    for k, v in results.items():
        if checking:
            check(receipt(k) == [{j: str(y) for j, y in row.items()} for row in v])
        else:
            write(k, v)
        print(k, len(v), flush=True)
    for r in results["aspen_paired"]:
        if r["primary"]:
            print(r["other"], r["f1"], r["lo_f1"], r["hi_f1"], flush=True)


if __name__ == "__main__":
    main({"export": False, "verify": True}[sys.argv[1]])
