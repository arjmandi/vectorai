"""Grader-only attribution. No reader change and no dropped examples."""

import json
from collections import Counter

import numpy as np
from window_data import ROOT, index, material
from window_isolate import worker
from window_score import PACKETS, STORE, TOTAL

from common import save_json, verify
from interpreter import answer, transfer
from machine import attributes
from stories import parse


def correct(fs, source, q):
    r = answer(fs, q.question, q.prefix)
    return (
        r.answer == q.answer
        and set(r.evidence) == set(q.support)
        and all(fs[i] == source[i] for i in q.support)
    )


def trace(src, fs, q, lines, story_start):
    literal = answer(src, q.question, q.prefix)
    pred = answer(fs, q.question, q.prefix)
    cond = correct(src, src, q)
    info = dict(
        question=q.question,
        prefix=q.prefix,
        expected=q.answer,
        expected_rows=q.support,
        answer=pred.answer,
        chosen=pred.evidence,
        truth_answer=literal.answer,
        truth_evidence=literal.evidence,
    )
    if not cond:
        reason = "literal"
    elif any(src[i] != fs[i] for i in q.support):
        reason = "lost_support"
    else:
        reason = "interference"
    if q.question.split()[0] in ("What", "Who"):
        query = q.question.rstrip("?").split()
        valid = [
            [i, transfer(src[i], query)]
            for i in range(story_start, q.prefix)
            if src[i].verb == "give" and transfer(src[i], query)
        ]
        info["matching_transfers"] = valid
        info["distinct_answers"] = len({a for i, a in valid})
        if not cond and info["distinct_answers"] > 1:
            reason = "multiple_transfers"
    where = sorted(set((*q.support, *literal.evidence, *pred.evidence)))
    info["rows"] = [[i, lines[i], list(fs[i])] for i in where]
    info["reason"] = reason
    return info


def main():
    data = index()
    out = []
    with worker() as reader:
        for i in range(TOTAL):
            doc = json.loads((STORE / f"{i:02}.json").read_text())
            for version in ("original", "edited"):
                lines, _, bench, pairs = material(data, i, version)
                src = list(map(parse, lines))
                starts = np.cumsum([0] + [len(d) for t in (2, 5, 9) for d, _ in data[t][i]])
                totals = []
                s = doc[version]
                for method in ("ode", "stack", "mean"):
                    k = s["chosen"][method]
                    path = PACKETS / f"{i:02}" / version / k
                    r = s["results"][k]
                    fs = attributes.typed(
                        reader.request(verify(path, r["sha256"]).read_bytes())["fields"]
                    )
                    report = {}
                    for key, qs, metric in (
                        ("bench", bench, "bench"),
                        ("intervention", pairs, "side"),
                    ):
                        if not qs:
                            continue
                        err = []
                        recover = 0
                        for q in qs:
                            if correct(fs, src, q):
                                recover += int(not correct(src, src, q))
                            else:
                                err.append(trace(src, fs, q, lines, int(starts[q.story])))
                        assert len(qs) - len(err) == int(np.sum(np.array(r[metric])[:, 1]))
                        report[key] = dict(failures=err, better_than_literal=recover)
                    totals.append(dict(method=method, **report))
                out.append(dict(source=i, version=version, readers=totals))
            if i % 4 == 3:
                print(i + 1, flush=True)
    stats = []
    for j in range(3):
        for stage in ("bench", "intervention"):
            counts = Counter(
                a["reason"] for r in out for a in r["readers"][j].get(stage, {}).get("failures", [])
            )
            wins = sum(r["readers"][j].get(stage, {}).get("better_than_literal", 0) for r in out)
            stats.append(
                dict(
                    method=out[0]["readers"][j]["method"],
                    stage=stage,
                    reasons=dict(counts),
                    wins=wins,
                )
            )
    print(stats)
    save_json(ROOT / "window-failures.json", dict(summary=stats, examples=out))


if __name__ == "__main__":
    main()
