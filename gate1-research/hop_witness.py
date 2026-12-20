"""Identify the decisions that break every occurrence of an annotated support window.

This is a post-score replay. Only a paid packet and the fixed question strings
reach the isolated worker. The grader inspects first and projected directions.
"""

import argparse
import csv
import json
import resource
from time import perf_counter as clock

import numpy as np
from counter_reader import compatible
from hop_choice import RATES, cap
from hop_extended import enlarged
from hop_grade import prompts, support
from hop_pilot import MODULES
from hop_report import collect, get
from hop_split import SPLIT, take
from hop_trial import paths
from modifier_wire import read
from public_worker import worker
from string_screen import small
from string_wire import KEYS, flat
from surface_fit import ROOT
from surface_grade import decoded

from common import digest, save_json, verify


def inspect(raw, first, ids, ans):
    if len(raw) != len(ids) or first is not None and len(first) != len(raw):
        raise ValueError("Inconsistent lengths")
    result = []
    lo, hi = ans["lo"], ans["hi"]
    for a, b in ans["exact"]:
        if not (0 <= lo <= a < b <= hi <= len(raw)):
            raise ValueError("Bad support interval")
        left, right = max(lo, a - 8), min(hi, b + 8)
        indices = list(range(left, right))
        after = [j for j in indices if ids[j] != raw[j]]
        before = None if first is None else [j for j in indices if first[j] != raw[j]]
        result.append(dict(answer=[a, b], bounds=[left, right], initial=before, final=after))
    return result


def event(tok, raw, first, ids, j, groups, match, signs):
    def spell(data):
        return decoded(tok, data[j : j + 1])

    row = dict(position=j, required=spell(raw), read=spell(ids), final_error=int(ids[j] != raw[j]))
    if first is not None:
        allowed = match[j]
        truth = groups[j] == raw[j]
        row.update(
            initial=spell(first),
            initial_error=int(first[j] != raw[j]),
            region=int(truth.any()),
            signs=int(np.count_nonzero(signs[j])),
            compatible=int(np.any(truth & allowed)),
            alternatives=int(allowed.sum()),
            initial_allowed=int(np.any((groups[j] == first[j]) & allowed)),
        )
    return row


def verify_record(client, assets, folder, arm, record, rate, doc, raw, truth, steps):
    tok, p, _, bank, _ = assets
    wire = verify(folder / arm, record["sha256"]).read_bytes()
    if len(wire) != cap(len(raw), rate):
        raise ValueError("Wrong length")
    z = client.ask(wire, prompts(doc))
    ids = z["ids"]
    original = z["first"]
    score = enlarged(tok, raw, ids, z["positions"], truth)
    if any(v != record[k] for k, v in score.items()):
        raise ValueError("Deployed response or grading changed")
    first = None
    group = matches = signs = None
    if arm in KEYS:
        first = original
        actual, setting, base = flat(wire)
        if actual != arm or record["write"]["setting"] != setting:
            raise ValueError("Changed endpoint")
        pkt, _ = read(base, p, bank)
        group = p["groups"][pkt["g"]]
        matches = compatible(p, pkt)
        signs = pkt["signs"]
        if record["first"] != int((raw == first).sum()) or record["lift_change"] != int(
            (first != ids).sum()
        ):
            raise ValueError("Changed first choices")
    elif len(original):
        raise ValueError("Unexpected lexical choices from continuous codec")
    trace = []
    for k in steps:
        x = score["trace"][k]
        windows = inspect(raw, first, ids, truth[k])
        if bool(x["evidence"]) != any(not w["final"] for w in windows):
            raise ValueError("Wrong support marker")
        affected = sorted({j for w in windows for j in w["final"] + (w["initial"] or [])})
        differences = [event(tok, raw, first, ids, j, group, matches, signs) for j in affected]
        trace.append(
            dict(
                step=k,
                truth=x["truth"],
                answer=x["predicted"],
                response=[x["a"], x["b"]],
                verified=x["verified"],
                evidence=x["evidence"],
                windows=windows,
                differences=differences,
            )
        )
    return dict(
        arm=arm,
        bytes=len(wire),
        sha256=record["sha256"],
        trace=trace,
        read_s=float(z["read_s"]),
        peak=int(z["peak"]),
    )


def run(rate, dev):
    start = clock()
    scope = "dev" if dev else "held"
    dest = f"hop-{scope}-{rate}"
    proof = ROOT / (dest + "-audit.json")
    if json.loads(proof.read_text())["packets"] != (16 if dev else 576):
        raise ValueError("Complete the registered rate first")
    items = collect(rate, dev=dev)
    with (ROOT / (dest + "-comparisons.csv")).open(newline="") as f:
        rival = next(r["rival"] for r in csv.DictReader(f) if r["metric"] == "steps")
    assets = small()
    tok = assets[0]
    by = {src["i"]: (doc, raw) for src, doc, raw in take(tok, json.loads(SPLIT.read_text()), scope)}
    records = []
    with worker(MODULES, "hop_reader") as c:
        for item in items:
            i = item["source"]["i"]
            steps = [
                k
                for k, x in enumerate(get(item, "field")["trace"])
                if k and (dev or not x["evidence"])
            ]
            if not steps:
                continue
            doc, raw = by[i]
            _, folder = paths(scope, rate, i)
            truth = support(tok, raw, doc)
            arms = {
                a: item["selected"] if a == "selector" else a for a in ("field", rival, "selector")
            }
            cases = []
            for arm in dict.fromkeys(arms.values()):
                cases.append(
                    verify_record(
                        c, assets, folder, arm, get(item, arm), rate, doc, raw, truth, steps
                    )
                )
            records.append(
                dict(
                    i=i,
                    arms=arms,
                    steps=steps,
                    cases=cases,
                    teacher=[get(item, "teacher")["trace"][k]["evidence"] for k in steps],
                    raw_verified=[get(item, "wording")["trace"][k]["verified"] for k in steps],
                )
            )
            print(i, steps, len(cases), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / (dest + "-witness.json"),
        dict(
            source=digest(proof),
            rate=rate,
            steps_rival=rival,
            missing_only=not dev,
            steps=sum(len(r["steps"]) for r in records),
            replays=sum(len(r["cases"]) for r in records),
            records=records,
            elapsed=clock() - start,
            host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rate", choices=RATES)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run(args.rate, args.dev)
