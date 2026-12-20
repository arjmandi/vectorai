"""Descriptive development study of goal-specific writing. Both caps are mandatory."""

import argparse
import json
from collections import Counter

from counter_report import ALL, PRIMARY, RIVALS, arm, cost, disagreements, pair, weigh
from counter_trial import SIDES
from number_fit import AIMS, MANIFEST, RATES
from number_run import bounds, record, validate, writer_rows
from qa_report import DRAWS, draws, gain
from surface_fit import ROOT

from common import digest, save_csv, save_json, verify

SEED = 191784
FAMILY = 3 * len(PRIMARY) * len(RATES)


def all_rows(pilot, archived):
    files = ROOT / ("number-read-pilot.json" if pilot else "number-read.json")
    receipt = json.loads(files.read_text())
    spec = json.loads(MANIFEST.read_text())["dev"]["rows"]
    data, writes = writer_rows(pilot, archived)
    outcomes = {}
    for ((i, cap, side), row), entry in zip(writes.items(), receipt["rows"], strict=True):
        path = record(i, cap, side)
        if path.name != entry["name"]:
            raise ValueError("Invalid order")
        output = json.loads(verify(path, entry["sha256"]).read_text())
        validate(output, row, spec[i])
        outcomes[i, cap, side] = output
    if receipt["packets"] != len(writes) * 20 * 2:
        raise ValueError("Incorrect record count")
    return (
        spec[: len(writes) // 4],
        writes,
        outcomes,
        dict(
            source=digest(files),
            flags=data["labels"],
            flag_seconds=data["flag_seconds"],
            flag_bytes=data["flag_bytes"],
            packets=receipt["packets"],
            encoded_s=sum(row["encoded_s"] for row in writes.values()),
            writer_peak=max(row["writer_peak"] for row in writes.values()),
            grader_peak=max(row["grader_peak"] for row in outcomes.values()),
            grader_peak_mlx=max(row["grader_peak_mlx"] for row in outcomes.values()),
        ),
    )


def combine(aim, cap, spec, writes, reads):
    seq = []
    for i, meta in enumerate(spec):
        row = dict(
            i=i,
            n=meta["n"],
            cap=cap,
            group=meta["group"],
            questions=meta["queries"],
            positions=meta["positions"],
            targets=meta["targets"],
            sides={},
        )
        for side in SIDES:
            fit = writes[i, cap, side]
            output = reads[i, cap, side]
            records = fit["modes"][aim]
            results = output["modes"][aim]
            merged = {
                k: {**r, "write": records["outcomes"][k]["write"]}
                for k, r in results["outcomes"].items()
            }
            row["sides"][side] = dict(
                energy=fit["energy"],
                center=fit["center"],
                selected=records["selected"],
                outcomes=merged,
                teacher=output["teacher"],
            )
        seq.append(row)
    return seq


def details(rows, method):
    items = [arm(r["sides"][s], method) for r in rows for s in SIDES]
    estimates = [
        x["write"]["digit_mismatch"] for x in items if "digit_mismatch" in x.get("write", {})
    ]
    return dict(
        estimated=sum(estimates) if estimates else "",
        first_digit_errors=sum(x["first_digits"] for x in items)
        if "first_digits" in items[0]
        else "",
        digit_errors=sum(x["digits"] for x in items) if "digits" in items[0] else "",
    )


def checks(stats):
    for k in PRIMARY:
        z = {a: {m: stats[a][m][k] for m in ALL} for a in AIMS}
        sign = -1 if k == "rrse" else 1
        for a in AIMS:
            yield dict(metric=k, scope=a, **gain(z[a], "field", RIVALS, sign, FAMILY))
        x = {a: z[a]["field"] for a in AIMS}
        yield dict(metric=k, scope="field_change", **gain(x, "digits", ["base"], sign, FAMILY))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    summarize(args.pilot, all_rows(args.pilot, args.archived))


def summarize(pilot, bundle, *, prefix="number"):
    if prefix not in ("number", "zone-selected"):
        raise ValueError("Invalid report stem")
    spec, writes, reads, price = bundle
    ceilings = json.loads((ROOT / "counter-prompt-ceiling.json").read_text())["dev"]["rows"]
    audit = dict(
        **price,
        pairs=len(spec),
        questions=sum(x["queries"] for x in spec),
        edits=sum(len(x["positions"]) for x in spec),
        draws=0 if pilot else DRAWS,
        family=FAMILY,
        seed=SEED,
        by_cap={},
    )
    if not pilot and (len(spec), audit["edits"], audit["questions"]) != (7, 62, 59):
        raise ValueError("Development set incomplete")
    w = draws([x["group"] for x in spec], SEED)
    summary = []
    all_tests = []
    prices = []
    pairs = []
    for cap in RATES:
        stats = {}
        sequences = {}
        for aim in AIMS:
            seq = combine(aim, cap, spec, writes, reads)
            sequences[aim] = seq
            stats[aim] = {}
            for m in ALL:
                group = [pair(row, m) for row in seq]
                if any(
                    x["both"] > y["possible"]
                    for x, y in zip(group, ceilings[: len(group)], strict=True)
                ):
                    raise ValueError("Prompt conflicts violated")
                pairs.extend(dict(cap=cap, aim=aim, **r) for r in group)
                stats[aim][m], line = weigh(group, w)
                summary.append(dict(cap=cap, aim=aim, **line, **details(seq, m)))
                if m != "teacher":
                    prices.append(dict(cap=cap, aim=aim, **cost(seq, m)))
        comparison = list(checks(stats))
        all_tests.extend(dict(cap=cap, **x) for x in comparison)
        block = {}
        for aim in AIMS:
            top = next(
                x["rival"] for x in comparison if x["scope"] == aim and x["metric"] == "both"
            )
            seq = sequences[aim]
            chosen = [r["sides"][s]["selected"] for r in seq for s in SIDES]
            block[aim] = dict(selector=dict(Counter(chosen)), cases=disagreements(seq, top))
        block["switched"] = {
            m: sum(
                arm(a["sides"][s], m)["sha256"] != arm(b["sides"][s], m)["sha256"]
                for a, b in zip(*sequences.values(), strict=True)
                for s in SIDES
            )
            for m in ALL
            if m != "teacher"
        }
        audit["by_cap"][cap] = block
    if len(all_tests) != FAMILY:
        raise ValueError("Incomplete testing family")
    stem = prefix + "-pilot" if pilot else prefix
    certificates = [
        dict(i=i, cap=cap, side=side, method=m, **limits)
        for (i, cap, side), row in reads.items()
        for m, limits in bounds(row, writes[i, cap, side]).items()
    ]
    save_csv(ROOT / f"{stem}-bounds.csv", certificates)
    for label, table in (("summary", summary), ("costs", prices), ("pairs", pairs)):
        save_csv(ROOT / f"{stem}-{label}.csv", table)
    if not pilot:
        save_csv(ROOT / f"{prefix}-comparisons.csv", all_tests)
    save_json(ROOT / f"{stem}-audit.json", audit)
    print("verified", price["packets"], len(spec), audit["questions"], audit["edits"])


if __name__ == "__main__":
    main()
