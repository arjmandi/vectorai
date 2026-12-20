"""Paired evaluation of entropy-coded observations on complete development quartets."""

import argparse
import json
from collections import Counter

from contrast_report import RIVALS as PREVIOUS
from contrast_report import collect as prior
from qa_report import draws, gain
from scope_report import PRIMARY, counts, summary
from scope_sources import VERSIONS
from sign_build import CAP, DIRECT, FULL, SPEC, read_spec
from sign_packet import GUIDES, WIDTHS
from sign_run import filename, verify_case
from state_report import collect as projected
from state_run import ARMS as PROJECTORS
from surface_fit import ROOT

from common import save_csv, save_json

SEED = 915051
CURRENT = (*DIRECT, "selector")
OLDER = (*PREVIOUS, *("state_" + k for k in PROJECTORS if k != "field"))
ALL = (*CURRENT, *OLDER)
MENUS = {"matched": CURRENT, "previous": OLDER, "all": ALL, "unchanged": ("state_field",)}
FAMILY = len(MENUS) * len(PRIMARY)


def collect(archive=False):
    old, _ = prior(archive)
    extra = {(r["i"], r["version"]): r for r in projected(archive) if r["cap"] == CAP}
    loaded = read_spec(archive)
    by_source = {}
    for item in loaded:
        i, v = item["i"], item["version"]
        case = json.loads(filename(item).read_text())
        verify_case(item, case)
        a, b = old[i]["sides"][v], extra[i, v]
        if any(
            case[k] != a[k] or case[k] != b[k]
            for k in ("i", "version", "group", "target", "uid", "center")
        ):
            raise ValueError("Earlier target changed")
        out = case["outcomes"]
        if set(out).intersection(OLDER):
            raise ValueError("Duplicate method")
        for g in GUIDES:
            out[g].update(write=item["records"][g])
        out.update({k: a["outcomes"][k] for k in PREVIOUS})
        out.update({"state_" + k: b["outcomes"][k]["new"] for k in PROJECTORS})
        case["pre_s"] = item["pre_s"]
        by_source[i, v] = case
    result = []
    for i in range(5):
        sides = {v: by_source[i, v] for v in VERSIONS}
        if len(set(r["group"] for r in sides.values())) != 1:
            raise ValueError("Changed source group")
        result.append(dict(i=i, group=by_source[i, "original"]["group"], sides=sides))
    return result


def account(items, g, direct=DIRECT, cap=CAP):
    seq = [x["outcomes"][x["selected"] if g == "selector" else g] for x in items]
    attempts = direct if g == "selector" else (g,)
    writes = [r["write"] for r in seq]
    debits = [w["rate"] for w in writes]
    rate = {
        k: sum(r[k] for r in debits)
        for k in ("header", "regions", "prefix", "interval", "signs", "extra", "padding")
    }
    if (
        8 * (cap * len(seq) - rate["header"] - rate["regions"] - rate["padding"])
        != rate["prefix"] + rate["interval"]
    ):
        raise ValueError("Wrong debit")
    if rate["signs"] != rate["prefix"] + rate["extra"]:
        raise ValueError("Sign mismatch")
    pre = sum(x["pre_s"] for x in items)
    fit = sum(x["outcomes"][a]["write"]["fit_s"] for a in attempts for x in items)
    return dict(
        method=g,
        records=len(seq),
        bytes=len(seq) * cap,
        **rate,
        # Count the full *expanded* observation record whose source header is 32 B.
        full=sum(r["regions"] + 32 + r["signs"] // 8 == FULL for r in debits),
        exact_state=sum(x["sse"] == 0 for x in seq),
        raw=sum(w["setting"] == 0 for w in writes),
        write_s=pre + fit,
        separate_s=len(attempts) * pre + fit,
        peak=max(x["peak"] for x in seq),
        **{
            k: sum(x[k] for x in seq)
            for k in (
                "read_s",
                "solve_s",
                "decode_s",
                "lift_s",
                "lex_s",
                "bind_s",
                "qa_s",
                "wall_s",
            )
        },
        calls=sum(x["info"]["calls"] + x["info"]["endpoint_calls"] for x in seq),
    )


def scan(items, opponents=ALL, method="field"):
    quality = Counter()
    examples = {}
    for x in items:
        out = x["outcomes"]
        field = out[method]

        def flag(k, current=out, selected=x["selected"]):
            return current[selected if k == "selector" else k]

        best = min(flag(k)["sse"] for k in opponents)
        quality["state_win"] += int(field["sse"] < best)
        quality["state_tie"] += int(field["sse"] == best)
        for label in ("binding", "neural"):
            for j in range(2):
                f = field[label][j]["verified"]
                d = any(flag(k)[label][j]["verified"] for k in opponents)
                quality[label + "_exclusive"] += int(f and not d)
                quality[label + "_missed"] += int(d and not f)
                if (f != d or not f) and label not in examples:
                    examples[label] = dict(
                        i=x["i"],
                        version=x["version"],
                        j=j,
                        field=field[label][j],
                        first_miss=field["failure"],
                        rivals=[k for k in opponents if flag(k)[label][j]["verified"]],
                    )
        if field["failure"] and "piece" not in examples:
            examples["piece"] = dict(i=x["i"], version=x["version"], example=field["failure"])
    return dict(counts=dict(quality), examples=examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    groups = collect(args.archived)
    items = [x for r in groups for x in r["sides"].values()]
    w = draws([x["group"] for x in groups], SEED)
    scores = {}
    table = []
    rows = []
    for k in ("field", *ALL, "state_field"):
        values = [counts(x, k) for x in groups]
        scores[k], info = summary(values, w)
        rows.extend(values)
        table.append(info)
    tests = []
    for metric in PRIMARY:
        z = {k: r[metric] for k, r in scores.items()}
        for name, opponents in MENUS.items():
            tests.append(
                dict(
                    metric=metric,
                    scope=name,
                    **gain(z, "field", opponents, -1 if metric == "rrse" else 1, FAMILY),
                )
            )
    if len(tests) != FAMILY:
        raise ValueError("Incomplete panel")
    inventory = json.loads(SPEC.read_text())
    audit = dict(
        packets=len(items) * len(GUIDES),
        candidates=len(items) * len(GUIDES) * len(WIDTHS),
        cap=CAP,
        draws=10000,
        seed=SEED,
        tests=FAMILY,
        passes={k: sum(t["passes"] for t in tests if t["scope"] == k) for k in MENUS},
        selectors=dict(Counter(x["selected"] for x in items)),
        writer_peak=inventory["peak"],
        encoding_s=sum(r["encoder_s"] for r in inventory["rows"]),
        grader_peak=max(x["grader_peak"] for x in items),
        **scan(items),
    )
    save_json(ROOT / "sign-audit.json", audit)
    for name, records in [
        ("summary", table),
        ("sources", rows),
        ("comparisons", tests),
        ("costs", [account(items, k) for k in ("field", *CURRENT)]),
    ]:
        save_csv(ROOT / f"sign-{name}.csv", records)
    print("verified", audit["packets"], audit["candidates"], len(tests), flush=True)


if __name__ == "__main__":
    main()
