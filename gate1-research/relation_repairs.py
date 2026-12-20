"""One-at-a-time restoration and damage tests on the completed 2,048-byte panel.

All replacements happen after an isolated read and require reference data.
They diagnose sensitivity. They never qualify as reader predictions.
"""

import resource
from collections import Counter
from time import perf_counter as clock

import numpy as np
from drop_data import align
from drop_grade import grade
from relation_assets import shared
from relation_blocks import collection
from relation_head import Head
from relation_report import collect
from relation_witness import recovered
from surface_fit import ROOT
from surface_grade import decoded

from common import save_json

CAP = 2048
LABEL = f"relation-held-{CAP}-"
ARMS = ("field", "stack", "policy")


def near(index, start, end):
    return max(0, start - index, index - end + 1)


def probes(pred, truth, span, read):
    if len(pred) != len(truth):
        raise ValueError("Mismatched positions")
    a, b = span
    if not 0 <= a < b <= len(pred):
        raise ValueError("Bad reference interval")
    errors = [int(j) for j in np.flatnonzero(pred != truth)]
    all_errors = frozenset(errors)
    results = {}

    def test(restored):
        code = frozenset(restored)
        if code not in results:
            candidate = pred.copy()
            for j in code:
                candidate[j] = truth[j]
            results[code] = read(candidate)
        return results[code]

    base = test([])
    clean = test(errors)
    single = []
    for j in errors:
        single.append(
            dict(j=j, distance=near(j, a, b), repaired=test([j]), damaged=test(all_errors - {j}))
        )
    by_range = {str(w): test([j for j in errors if near(j, a, b) <= w]) for w in (0, 8, 48)}
    return base, clean, single, by_range, len(results)


def experiment(head, tok, doc, ids, row, j):
    q = doc.question_rows[j]
    source = type(doc)(doc.text, doc.ids, [q], doc.uid, doc.group)
    full = row["teacher"]["trace"][j]

    def read(z):
        pos = head.spans(tok, z, [q["question"]])
        trace = grade(source, tok, z, pos)["trace"][0]
        return dict(ok=int(trace["verified"]), span=trace["range"])

    base, clean, single, area, calls = probes(ids, doc.ids, full["range"], read)
    for result in single:
        p = result["j"]
        if result["repaired"]["ok"] or not result["damaged"]["ok"]:
            result["input"] = decoded(tok, ids[p : p + 1])[:24]
            result["target"] = decoded(tok, doc.ids[p : p + 1])[:24]
    return dict(
        qid=q["qid"],
        j=j,
        i=row["i"],
        base=base,
        clean=clean,
        single=single,
        area=area,
        calls=calls,
        reference=full["range"],
    )


def counts(cases):
    c = Counter()
    for x in cases:
        c["lost"] += 1
        c["stable"] += int(x["stable"])
        c["clean_ok"] += x["clean"]["ok"]
        c["single_checks"] += len(x["single"])
        if not x["stable"] or not x["clean"]["ok"]:
            continue
        c["eligible"] += 1
        for radius, trial in x["area"].items():
            c["fixed_" + radius] += trial["ok"]
        good = {z["j"] for z in x["single"] if z["repaired"]["ok"]}
        bad = {z["j"] for z in x["single"] if not z["damaged"]["ok"]}
        c["isolated_damage"] += int(bool(bad))
        c["single_fix"] += int(bool(good))
        c["same_switch"] += int(bool(good & bad))
        c["switch_elsewhere"] += int(
            any(z["j"] in good & bad and z["distance"] > 0 for z in x["single"])
        )
        c["switch_beyond_8"] += int(
            any(z["j"] in good & bad and z["distance"] > 8 for z in x["single"])
        )
        c["several_required"] += int(not good)
    return dict(c)


def main():
    start = clock()
    rows = collect(CAP)
    assets = shared()
    tok = assets[1]
    head = Head(assets[0])
    docs = collection(tok)[0]["held"]
    totals = {k: [] for k in ARMS}
    calls = 0
    for row, text in zip(rows, docs, strict=True):
        doc = align(tok, text)
        if row["uid"] != doc.uid:
            raise ValueError("Source mismatch")
        saved = {}
        cache = {}
        for arm in ARMS:
            key = row["selected"] if arm == "policy" else arm
            t = row["teacher"]["trace"]
            o = row["outcomes"][key]
            for j, (ref, ob) in enumerate(zip(t, o["trace"], strict=True)):
                if ref["qid"] != ob["qid"] or ob["qid"] != doc.question_rows[j]["qid"]:
                    raise ValueError("Prompt order mismatch")
                if not ref["verified"] or ob["verified"]:
                    continue
                if key not in saved:
                    saved[key] = recovered(assets, row, key, CAP)
                    if sum(saved[key] == doc.ids) != o["top1"]:
                        raise ValueError("Recovery mismatch")
                if (key, j) not in cache:
                    x = experiment(head, tok, doc, saved[key], row, j)
                    calls += x["calls"]
                    x["stable"] = (
                        x["base"]["ok"] == ob["verified"] and x["base"]["span"] == ob["range"]
                    )
                    cache[key, j] = x
                totals[arm].append(dict(**cache[key, j], key=key))
        if cache:
            print(row["i"], len(cache), calls, round(clock() - start, 1), flush=True)
    stats = {k: counts(v) for k, v in totals.items()}
    save_json(
        ROOT / (LABEL + "repairs.json"),
        dict(
            cap=CAP,
            calls=calls,
            by_arm=stats,
            cases=totals,
            wall_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_mlx=head.peak(),
        ),
    )
    print("verified", calls, [len(x) for x in totals.values()])


if __name__ == "__main__":
    main()
