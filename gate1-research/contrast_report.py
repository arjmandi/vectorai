"""Only after both allocations and the 21 earlier programs have been verified."""

import argparse
import json
from collections import Counter

from contrast_build import ARMS, CAP, SCHEDULE, SPEC, read_spec
from contrast_run import filename, verify_case
from qa_report import draws, gain
from scope_report import PRIMARY, counts, summary
from scope_sources import VERSIONS
from sketch_compare import choose
from sketch_report import DIRECT as OLDER
from sketch_report import collect as prior
from surface_fit import ROOT

from common import save_csv, save_json

SEED = 423012
DYNAMIC = tuple(k for k in ARMS if k.endswith("_field"))
DIRECT = tuple(k for k in ARMS if k not in DYNAMIC)
PICK = dict(chosen_field=DYNAMIC, chosen_direct=DIRECT)
ALL = (*ARMS, *PICK)
RIVALS = (*DIRECT, "chosen_direct", *OLDER, "older_direct")
FAMILY = len(PRIMARY) * (2 * len(SCHEDULE) + 1)


def collect(archived):
    earlier = prior(archived)
    teachers = {
        (r["i"], r["version"]): r
        for r in json.loads((ROOT / "contrast-teacher.json").read_text())["rows"]
    }
    cases = {}
    choices = []
    for src in read_spec():
        i, v = src["i"], src["version"]
        case = json.loads(filename(src).read_text())
        verify_case(src, case, archived)
        a = earlier[i]["sides"][v]
        if (
            any(case[k] != a[k] for k in ("i", "version", "group", "uid", "target"))
            or a["center"] != src["center"]
        ):
            raise ValueError("Earlier cases differ")
        out = case["outcomes"]
        for key in ARMS:
            out[key]["write"] = src["records"][key]
        out.update({k: a["outcomes"][k] for k in OLDER})
        ref = teachers[i, v]
        if ref["uid"] != src["uid"] or ref["target"] != src["target"]:
            raise ValueError("Changed teacher")
        case["teacher"] = ref["teacher"]
        out["wording"] = ref["wording"]
        losses = {k: r["sse"] for k, r in out.items()}
        picked = {}
        for name, keys in {**PICK, "older_direct": OLDER}.items():
            key = choose(losses, keys)
            out[name] = out[key]
            picked[name] = key
        choices.append(dict(i=i, version=v, **picked))
        case.update(energy=src["energy"], center=src["center"])
        cases[i, v] = case
    result = []
    for i in range(5):
        sides = {v: cases[i, v] for v in VERSIONS}
        groups = {s["group"] for s in sides.values()}
        if len(groups) != 1:
            raise ValueError("Mismatched variants")
        result.append(dict(i=i, sides=sides, group=next(iter(groups))))
    return result, choices


def details(panel, key):
    cases = [s["outcomes"] for entry in panel for s in entry["sides"].values()]
    selected = [s[key] for s in cases]
    attempts = PICK.get(key, [key])
    costs = [x["write"]["rate"] for x in selected]
    debit = {
        k: sum(r[k] for r in costs) for k in ("header", "regions", "angles", "extra", "padding")
    }
    if (
        8 * (CAP * len(selected) - debit["header"] - debit["regions"] - debit["padding"])
        != debit["angles"] + debit["extra"]
    ):
        raise ValueError("Record accounting mismatch")
    work = sum(sum(s[k]["write"]["write_s"] for k in attempts) for s in cases)
    lifts = sum(sum(s[k]["solve_s"] for k in attempts) for s in cases) if key in PICK else 0
    return dict(
        method=key,
        bytes=CAP * len(selected),
        **debit,
        independent_writes_s=work,
        selection_trial_s=lifts,
        serial_s=work + lifts,
        peak=max(x["peak"] for x in selected),
        **{
            k: sum(x[k] for x in selected)
            for k in (
                "read_s",
                "solve_s",
                "lex_s",
                "qa_s",
                "bind_s",
                "wall_s",
                "covered",
                "omitted",
                "plane_error",
                "first_correct",
            )
        },
        **{f"sites_{j}": sum(x["distribution"][j] for x in selected) for j in range(3)},
    )


def examples(panel, key, rival):
    notes = {}
    tally = Counter()
    for row in panel:
        for v, s in row["sides"].items():
            out = s["outcomes"]
            x, y = out[key], out[rival]
            tally["state_better"] += int(x["sse"] < min(out[m]["sse"] for m in RIVALS))
            tally["state_tied"] += int(x["sse"] == min(out[m]["sse"] for m in RIVALS))
            if x["crossed"]:
                notes.setdefault("plane_failure", dict(i=row["i"], version=v, case=x["crossed"]))
            for head in ("binding", "neural"):
                for j in range(2):
                    f = x[head][j]["verified"]
                    d = y[head][j]["verified"]
                    label = (
                        ("both" if d else "field_only")
                        if f
                        else ("direct_only" if d else "neither")
                    )
                    name = head + "_" + label
                    tally[name] += 1
                    tally[head + "_exclusive"] += int(
                        f and not any(out[m][head][j]["verified"] for m in RIVALS)
                    )
                    notes.setdefault(
                        name,
                        dict(
                            i=row["i"],
                            version=v,
                            j=j,
                            field=x[head][j],
                            direct=y[head][j],
                            field_miss=x["failure"],
                            direct_miss=y["failure"],
                        ),
                    )
    return dict(rival=rival, counts=dict(tally), cases=notes)


def analyze(panel):
    w = draws([x["group"] for x in panel], SEED)
    scores = {}
    totals = []
    sources = []
    for key in (*ALL, *OLDER, "older_direct", "teacher", "wording"):
        rows = [counts(x, key) for x in panel]
        scores[key], record = summary(rows, w)
        totals.append(record)
        sources.extend(rows)
    checks = []
    for metric in PRIMARY:
        z = {k: v[metric] for k, v in scores.items()}
        sign = -1 if metric == "rrse" else 1
        for key in (*DYNAMIC, "chosen_field"):
            menus = {"global": RIVALS}
            if key != "chosen_field":
                menus["matched"] = [k for k in DIRECT if k.split("_")[0] == key.split("_")[0]]
            for label, opponents in menus.items():
                checks.append(
                    dict(metric=metric, contrast=label, **gain(z, key, opponents, sign, FAMILY))
                )
    if len(checks) != FAMILY:
        raise ValueError("Incomplete inference")
    details_by_key = {}
    for key in (*DYNAMIC, "chosen_field"):
        rival = next(
            r["rival"]
            for r in checks
            if r["method"] == key
            and r["metric"] == "binding_verified"
            and r["contrast"] == "global"
        )
        details_by_key[key] = examples(panel, key, rival)
    return dict(
        summary=totals, comparisons=checks, sources=sources, costs=[details(panel, k) for k in ALL]
    ), details_by_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    panel, choices = collect(args.archived)
    out, cross = analyze(panel)
    receipt = json.loads(SPEC.read_text())
    for name, rows in out.items():
        save_csv(ROOT / f"contrast-{name}.csv", rows)
    summary = dict(
        packets=len(ARMS) * len(choices),
        cap=CAP,
        records=len(choices),
        seed=SEED,
        draws=10000,
        tests=FAMILY,
        passes=sum(r["passes"] for r in out["comparisons"]),
        choices=choices,
        discordance=cross,
        writer_peak=receipt["peak"],
        encoding_s=sum(x["encoder_s"] for x in receipt["rows"]),
        grader_peak=max(s["grader_peak"] for a in panel for s in a["sides"].values()),
    )
    save_json(ROOT / "contrast-audit.json", summary)
    print("verified", summary["packets"], summary["tests"])


if __name__ == "__main__":
    main()
