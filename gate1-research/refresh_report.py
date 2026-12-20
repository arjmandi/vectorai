"""Paired report on the filter, prefix policies and earlier isolated rivals."""

import argparse
import json
from collections import Counter

from qa_report import draws, gain
from refresh_fit import CAP, DIRECT, PROGRAMS
from refresh_run import PANEL
from scope_report import PRIMARY, arm, counts, summary
from scope_sources import VERSIONS
from sign_report import ALL as PREVIOUS
from sign_report import account, scan
from sign_report import collect as prefix
from sign_run import filename, verify_case
from surface_fit import ROOT

from common import save_csv, save_json

SEED = 408153
MATCHED = (*DIRECT, "selector")
OLDER = tuple("prev_" + k for k in PREVIOUS)
ALL = (*MATCHED, *OLDER)
MENUS = {"matched": MATCHED, "prior_direct": OLDER, "all": ALL, "earlier_field": ("prev_field",)}
FAMILY = len(MENUS) * len(PRIMARY)


def collect(archive=False, panel=PANEL, ref=prefix, competitors=PREVIOUS):
    old = ref(archive)
    by_source = {}
    for item in panel.read_spec(archive):
        case = json.loads(filename(item, panel).read_text())
        verify_case(item, case, panel)
        i, v = item["i"], item["version"]
        prev = old[i]["sides"][v]
        if any(
            case[k] != prev[k]
            for k in ("i", "version", "group", "target", "center", "uid", "energy")
        ):
            raise ValueError("Different target or prompts")
        out = case["outcomes"]
        for g in PROGRAMS:
            out[g]["write"] = item["records"][g]
        for k in (*competitors, "field"):
            out["prev_" + k] = arm(prev, k)
        case["pre_s"] = item["pre_s"]
        by_source[i, v] = case
    result = []
    for i in range(5):
        sides = {v: by_source[i, v] for v in VERSIONS}
        if len(set(s["group"] for s in sides.values())) != 1:
            raise ValueError("Mixed groups")
        result.append(dict(i=i, group=sides["original"]["group"], sides=sides))
    return result


def main(panel=PANEL, name_prefix="refresh", earlier=prefix, competitors=PREVIOUS, seed=SEED):
    older = tuple("prev_" + k for k in competitors)
    eligible = (*MATCHED, *older)
    menus = {
        "matched": MATCHED,
        "prior_direct": older,
        "all": eligible,
        "earlier_field": ("prev_field",),
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    groups = collect(args.archived, panel, earlier, competitors)
    items = [s for r in groups for s in r["sides"].values()]
    inventory = json.loads(panel.spec.read_text())
    w = draws([x["group"] for x in groups], seed)
    scores = {}
    rows = []
    table = []
    for k in ("field", *eligible, "prev_field"):
        values = [counts(x, k) for x in groups]
        scores[k], info = summary(values, w)
        rows.extend(values)
        table.append(info)
    tests = []
    for metric in PRIMARY:
        z = {k: r[metric] for k, r in scores.items()}
        for name, opponents in menus.items():
            tests.append(
                dict(
                    metric=metric,
                    scope=name,
                    **gain(z, "field", opponents, -1 if metric == "rrse" else 1, FAMILY),
                )
            )
    if len(tests) != FAMILY:
        raise ValueError("Incomplete panel")
    audit = dict(
        packets=len(items) * len(PROGRAMS),
        cap=CAP,
        draws=10000,
        seed=seed,
        tests=FAMILY,
        passes={k: sum(t["passes"] for t in tests if t["scope"] == k) for k in menus},
        selectors=dict(Counter(x["selected"] for x in items)),
        writer_peak=inventory["peak"],
        grader_peak=max(x["grader_peak"] for x in items),
        encoding_s=sum(r["encoder_s"] for r in inventory["rows"]),
        **scan(items, eligible),
    )
    audit["prefix"] = dict(
        better=sum(arm(x, "field")["sse"] < arm(x, "prev_field")["sse"] for x in items),
        tied=sum(arm(x, "field")["sse"] == arm(x, "prev_field")["sse"] for x in items),
    )
    save_json(ROOT / f"{name_prefix}-audit.json", audit)
    for name, r in [
        ("summary", table),
        ("sources", rows),
        ("comparisons", tests),
        ("costs", [account(items, k, DIRECT) for k in ("field", *MATCHED)]),
    ]:
        save_csv(ROOT / f"{name_prefix}-{name}.csv", r)
    print("verified", audit["packets"], len(tests), flush=True)


if __name__ == "__main__":
    main()
