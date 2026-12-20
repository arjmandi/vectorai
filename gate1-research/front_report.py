"""Paired development analysis. Recompute the best measured direct reader for every draw."""

import argparse
import json
from time import perf_counter as clock

from front_read import ARMS, SHEET, audit, complete, filename
from front_write import RATES, STYLES
from qa_report import draws, gain
from scope_report import PRIMARY, cost, counts, summary
from scope_sources import VERSIONS
from surface_fit import ROOT

from common import digest, save_csv, save_json

DIRECT = tuple(k for k in ARMS if k != "field")
SEED = 719053
FAMILY = 3 * len(PRIMARY) * len(RATES)


def records(sheet, archived=False):
    pin = digest(SHEET)
    list(complete(sheet))
    frames = {}
    for row in sheet:
        key = (row["i"], row["version"], row["cap"])
        a = json.loads(filename(row).read_text()) if archived else audit(row, pin)
        if key != (a["i"], a["version"], a["cap"]) or a["proposals"] != pin:
            raise ValueError("Wrong result")
        for style in STYLES:
            block = row["arms"][style]
            spec = a["outcomes"][style]
            if set(spec) != set(ARMS):
                raise ValueError("Missing or surplus arm")
            for k, outcome in spec.items():
                if outcome["n"] != row["n"] or len(outcome["binding"]) != 2:
                    raise ValueError("Missing position or answer")
                fit = block["encode_s"] + outcome["header_s"]
                outcome["write"] = dict(
                    fit_s=fit,
                    pre_s=block["pre_s"],
                    write_s=block["pre_s"] + fit,
                    rate=block["rate"],
                )
                if (
                    row["history"]["changed"] == 0
                    and a["outcomes"]["base"][k]["sha256"] != outcome["sha256"]
                ):
                    raise ValueError("Idle repair drift")
                if style == "checked" and a["outcomes"]["base"][k]["sha256"] == outcome["sha256"]:
                    for field in ("lexical_digest", "binding", "neural", "sse"):
                        if outcome[field] != a["outcomes"]["base"][k][field]:
                            raise ValueError("Unstable identical replay")
            frames[(*key, style)] = dict(
                group=a["group"], center=row["center"], energy=a["energy"], outcomes=spec
            )
    return frames


def table(frames, style, cap):
    seq = []
    for i in range(5):
        sides = {v: frames[i, v, cap, style] for v in VERSIONS}
        groups = {s["group"] for s in sides.values()}
        if len(groups) != 1:
            raise ValueError("Mixed group")
        seq.append(dict(i=i, group=next(iter(groups)), cap=cap, sides=sides))
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    start = clock()
    article = json.loads(SHEET.read_text())
    saved = records(article["rows"], args.archived)
    estimates, tests, costs, totals = [], [], [], []
    for cap in RATES:
        scores = {}
        for style in STYLES:
            seq = table(saved, style, cap)
            w = draws([x["group"] for x in seq], SEED)
            score = {}
            for key in ARMS:
                a = [counts(item, key) for item in seq]
                totals.extend(dict(cap=cap, style=style, **u) for u in a)
                score[key], s = summary(a, w)
                estimates.append(dict(cap=cap, style=style, **s))
                costs.append(dict(cap=cap, style=style, **cost(seq, key)))
            scores[style] = score
            for metric in PRIMARY:
                g = {k: score[k][metric] for k in ARMS}
                sign = -1 if metric == "rrse" else 1
                tests.append(
                    dict(
                        cap=cap,
                        contrast=style,
                        metric=metric,
                        **gain(g, "field", DIRECT, sign, FAMILY),
                    )
                )
        for metric in PRIMARY:
            g = {s: scores[s]["field"][metric] for s in STYLES}
            sign = -1 if metric == "rrse" else 1
            tests.append(
                dict(
                    cap=cap,
                    contrast="writer",
                    metric=metric,
                    **gain(g, "checked", ["base"], sign, FAMILY),
                )
            )
    if len(tests) != FAMILY:
        raise ValueError("Wrong family")
    led = dict(
        seed=SEED,
        draws=len(w) - 1,
        tests=FAMILY,
        packets=len(saved) * len(ARMS),
        sources=5,
        groups=len({a["group"] for a in seq}),
        shared=article["peak"],
        seconds=clock() - start,
        writer_comparisons=sum(r["passes"] for r in tests if r["contrast"] == "writer"),
        field_comparisons=sum(r["passes"] for r in tests if r["contrast"] != "writer"),
    )
    for name, rows in [
        ("summary", estimates),
        ("comparisons", tests),
        ("costs", costs),
        ("sources", totals),
    ]:
        save_csv(ROOT / f"front-{name}.csv", rows)
    save_json(ROOT / "front-audit.json", led)
    print(led, flush=True)


if __name__ == "__main__":
    main()
