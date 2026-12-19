"""Recheck one seen source and attribute exact equality losses."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import innovation as ic
import spectral as law
from common import verify
from innovation_data import items
from innovation_run import cases, location, path
from innovation_score import separate
from interpreter import answer
from machine import assets, attributes, observations, words
from phase_isolate import worker
from phase_score import observe, oracle

ROOT = Path(__file__).resolve().parent


def bounds(c, y, truth):
    _, index = np.unique(c, axis=0, return_inverse=True)
    groups = defaultdict(list)
    for i, k in enumerate(index.ravel()):
        groups[int(k)].append(i)
    many = [a for a in groups.values() if len(a) > 1]
    out = dict(
        distinct=len(groups),
        repeated=len(many),
        sse_floor=float(sum(np.sum((y[a] - y[a].mean(0)) ** 2) for a in many)),
    )
    for kind, labels in [("facts", truth.facts), ("wording", list(map(tuple, truth.slots)))]:
        losses = [len(a) - max(Counter(labels[i] for i in a).values()) for a in many]
        out[kind] = dict(conflicts=sum(v > 0 for v in losses), forced=sum(losses))
    return out


def main():
    head = np.load(assets.head())
    with np.load(assets.word_head()) as w:
        word = dict(w)
    manifest = {r["input"]: r for r in cases()}
    with open("results/exception-outcomes.csv") as f:
        prior = {(r["input"], r["method"]): r for r in csv.DictReader(f)}
    docs = {d.order: d for d in items(16)}
    track = {}
    with separate() as ode, worker("period") as direct:
        for version in ["structured", "edit42", "reordered"]:
            d = docs[version]
            y = np.load(verify(path(d.key), manifest[d.key]["sha256"]))
            t = observations.prepare(d, word)
            row = track[version] = {}
            for method, client in [("local_ode", ode), ("period", direct)]:
                prev = prior[d.key, method]
                wire = verify(location(d.key, method), prev["sha256"]).read_bytes()
                assert len(wire) == 2048
                result = client.request(wire)
                stats, pred = observe(result, t)
                assert stats["strict"] == int(prev["strict"])
                row[method] = stats
                if method == "local_ode":
                    b, q, f = ic.read(wire)
                    real = b.fit(y, f)
                    assert ic.encode(b, real, f, 2048, 0) == wire
                    row["before"] = bounds(b.expand(real), y, t)
                    row["after"] = bounds(b.expand(q), y, t)
                    row["projection_sse"] = float(np.sum((b.project(y) - y) ** 2))
                    row["real_sse"] = float(np.sum((law.endpoint(b.expand(real), f) - y) ** 2))
                    row["final_sse"] = float(np.sum((result["z"] - y) ** 2))
                    row["teacher"] = observe(oracle(y, head, word), t)[0]
                    if version == "structured":
                        edited = docs["edit42"]
                        idx = int(np.flatnonzero(edited.edits)[0])
                        shuffled = docs["reordered"].parts.index(d.parts[idx])
                        offsets = dict(structured=idx, edit42=idx, reordered=shuffled)
                        for j in [2, 3, 0, 1, 4, 5]:
                            i = shuffled * 6 + j
                            p = docs["reordered"].questions()[i].support[0]
                            if (
                                d.sentences()[idx * 9 + p % 9]
                                != edited.sentences()[idx * 9 + p % 9]
                            ):
                                break
                query = t.questions[offsets[version] * 6 + j]
                k = query.support[0]
                facts = attributes.typed(result["fields"])
                a = answer(facts, query.question, query.prefix)
                stats["example"] = dict(
                    row=k,
                    source=d.sentences()[k],
                    decoded=words.decode(result["slots"][[k]], word)[0],
                    fact=facts[k],
                    question=query.question,
                    expected=query.answer,
                    actual=a.answer,
                    verified=bool(pred.verified[offsets[version] * 6 + j]),
                )
            print(version, row, flush=True)
    (ROOT / "first.json").write_text(json.dumps(track, indent=2) + "\n")


if __name__ == "__main__":
    main()
