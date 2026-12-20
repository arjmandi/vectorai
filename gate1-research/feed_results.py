"""State and two-reader evidence checks under identical 416-byte headers and payload budgets."""

import argparse
import json
from collections import Counter

from feed_fit import CAP, SPEC, read_spec
from feed_run import PANEL
from feed_wire import DIRECT, FIELDS, PROGRAMS
from qa_report import draws, gain
from scope_report import PRIMARY, counts, summary
from scope_sources import VERSIONS
from sign_report import account, scan
from sign_run import filename, verify_case
from surface_fit import ROOT

from common import save_csv, save_json

SEED = 691871
KEY = "restart_force"
ELIGIBLE = (*DIRECT, "selector")
COUPLED = "field_selector"
MENUS = (
    ("old", KEY, ("reset_force", "restart_phase_force")),
    ("fixed", KEY, DIRECT),
    ("direct_choice", KEY, ELIGIBLE),
    ("both_select", COUPLED, ELIGIBLE),
)
FAMILY = len(MENUS) * len(PRIMARY)


def collect(archive=False):
    by_key = {}
    for item in read_spec(archive):
        case = json.loads(filename(item, PANEL).read_text())
        verify_case(item, case, PANEL)
        out = case["outcomes"]
        for g in PROGRAMS:
            out[g]["write"] = item["records"][g]
        if (
            min(DIRECT, key=lambda g: out[g]["sse"]) != case["selected"]
            or min(FIELDS, key=lambda g: out[g]["sse"]) != item["selected_field"]
        ):
            raise ValueError("Selection did not reproduce")
        case["pre_s"] = item["pre_s"]
        case["selected_field"] = item["selected_field"]
        out[COUPLED] = out[item["selected_field"]]
        by_key[item["i"], item["version"]] = case
    result = []
    for i in range(5):
        sides = {v: by_key[i, v] for v in VERSIONS}
        if len(set(s["group"] for s in sides.values())) != 1:
            raise ValueError("Mixed source ids")
        result.append(dict(i=i, group=sides["original"]["group"], sides=sides))
    if len(set(r["group"] for r in result)) != 5:
        raise ValueError("Unexpected group overlap")
    return result


def pricing(items, name):
    if name == COUPLED:
        copy = [dict(x, selected=x["selected_field"]) for x in items]
        return dict(account(copy, "selector", FIELDS, CAP), method=COUPLED)
    return account(items, name, DIRECT, CAP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    groups = collect(args.archived)
    items = [s for r in groups for s in r["sides"].values()]
    inventory = json.loads(SPEC.read_text())
    w = draws([x["group"] for x in groups], SEED)
    scores = {}
    rows = []
    table = []
    costs = []
    for k in (*PROGRAMS, "selector", COUPLED):
        values = [counts(x, k) for x in groups]
        scores[k], info = summary(values, w)
        rows.extend(values)
        table.append(info)
        costs.append(pricing(items, k))
    tests = []
    for metric in PRIMARY:
        z = {k: r[metric] for k, r in scores.items()}
        for name, method, rivals in MENUS:
            tests.append(
                dict(
                    metric=metric,
                    scope=name,
                    **gain(z, method, rivals, -1 if metric == "rrse" else 1, FAMILY),
                )
            )
    audit = dict(
        packets=len(items) * len(PROGRAMS),
        cap=CAP,
        draws=10000,
        seed=SEED,
        tests=len(tests),
        passes={k: sum(t["passes"] for t in tests if t["scope"] == k) for k, *_ in MENUS},
        selectors={k: dict(Counter(x[k] for x in items)) for k in ("selected", "selected_field")},
        writer_peak=inventory["peak"],
        grader_peak=max(x["grader_peak"] for x in items),
        encoding_s=sum(r["encoder_s"] for r in inventory["rows"]),
        diagnostics={k: scan(items, ELIGIBLE, k) for k in (*FIELDS, COUPLED)},
    )
    save_json(ROOT / "feed-416-audit.json", audit)
    for name, r in [
        ("summary", table),
        ("sources", rows),
        ("comparisons", tests),
        ("costs", costs),
    ]:
        save_csv(ROOT / f"feed-416-{name}.csv", r)
    print("verified", audit["packets"], len(tests), flush=True)


if __name__ == "__main__":
    main()
