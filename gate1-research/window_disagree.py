"""Grader-only discordance against aggregate winners and any measured direct recovery."""

import json
from time import perf_counter as clock

import numpy as np
from window_data import ROOT, index, material
from window_failures import correct
from window_isolate import worker
from window_report import RIVALS
from window_score import PACKETS, STORE, TOTAL

from common import save_json, verify
from grade import weights
from interpreter import answer
from machine import attributes
from stories import parse

DEST = ROOT / "discordance"


def evaluate(i, data, reader):
    doc = json.loads((STORE / f"{i:02}.json").read_text())
    content = {}
    for v in ("original", "edited"):
        lines, _, bench, qs = material(data, i, v)
        content[v] = lines, list(map(parse, lines)), bench, qs
    cache = {}

    def read(v, m):
        s = doc[v]
        k = s["chosen"].get(m, m)
        if (v, k) not in cache:
            path = verify(PACKETS / f"{i:02}" / v / k, s["results"][k]["sha256"])
            r = reader.request(path.read_bytes())
            cache[v, k] = attributes.typed(r["fields"])
        return cache[v, k]

    out = {}
    for tag, rival, total in (("benchmark", "mean", 960), ("pair", "point", 192)):
        versions = ("original", "edited") if tag == "pair" else ("original",)

        def grade(m, versions=versions, tag=tag, total=total):
            all_ok = np.ones(total, bool)
            for v in versions:
                _, truth, bench, qs = content[v]
                queries = bench if tag == "benchmark" else qs
                f = read(v, m)
                hit = np.array([correct(f, truth, q) for q in queries])
                all_ok &= hit
            s = doc[versions[-1]]
            r = s["results"][s["chosen"].get(m, m)]
            expected = (
                r["bench"]
                if tag == "benchmark"
                else r["chosen" if m in s["chosen"] else "fixed"]["pairs"]
            )
            assert np.sum(all_ok) == np.sum(np.array(expected)[:, 1])
            return all_ok

        a = grade("ode")
        b = grade(rival)
        both = int(np.sum(a & b))
        contested = np.flatnonzero(a | b)
        x = np.flatnonzero(a & ~b)
        y = np.flatnonzero(b & ~a)

        def example(j, versions=versions, tag=tag, rival=rival):
            rows = []
            for v in versions:
                lines, truth, bench, qs = content[v]
                q = (bench if tag == "benchmark" else qs)[j]
                record = dict(
                    version=v,
                    question=q.question,
                    prefix=q.prefix,
                    source=[lines[i] for i in q.support],
                    answer=q.answer,
                    support=q.support,
                )
                for k in ("ode", rival):
                    f = read(v, k)
                    response = answer(f, q.question, q.prefix)
                    record[k] = dict(
                        answer=response.answer,
                        rows=response.evidence,
                        facts=[list(f[i]) for i in q.support],
                        choice=doc[v]["chosen"][k],
                        correct=bool(correct(f, truth, q)),
                    )
                rows.append(record)
            return rows

        covered = {}
        if len(x):
            # Maintain the full eligible direct set. Once every ODE-only success has
            # one direct witness there is no need to evaluate the remaining witnesses.
            todo = set(map(int, x))
            for m in dict.fromkeys(
                ["deep", "stack", "point", "mean", "one", "frozen", "tied", *RIVALS]
            ):
                assert m in RIVALS
                trial = grade(m)
                wins = [j for j in sorted(todo) if trial[j]]
                for j in wins:
                    covered[j] = m
                todo.difference_update(wins)
                if not todo:
                    break
        out[tag] = dict(
            rival=rival,
            both=both,
            ode_only=len(x),
            direct_only=len(y),
            neither=total - len(contested),
            unwitnessed=len(x) - len(covered),
            ode_examples=[
                dict(index=int(j), rows=example(j), other_direct=covered.get(int(j))) for j in x
            ],
            direct_examples=[dict(index=int(j), rows=example(j)) for j in y],
        )
    return out


def main():
    data = index()
    t = clock()
    with worker() as reader:
        for i in range(TOTAL):
            dest = DEST / f"{i:02}.json"
            if dest.exists():
                continue
            save_json(dest, evaluate(i, data, reader))
            if i % 4 == 3:
                print(i + 1, round(clock() - t, 1), flush=True)
    stats = {}
    w = weights(np.zeros(TOTAL), 31319)
    for tag, n in [("benchmark", 960), ("pair", 192)]:
        rows = [json.loads((DEST / f"{i:02}.json").read_text())[tag] for i in range(TOTAL)]
        counts = {
            k: np.array([r[k] for r in rows])
            for k in ("both", "ode_only", "direct_only", "neither", "unwitnessed")
        }
        assert (sum(counts[k] for k in counts if k != "unwitnessed") == n).all()
        delta = 100 * w @ (counts["ode_only"] - counts["direct_only"]) / (TOTAL * n)
        stats[tag] = dict(
            rival=rows[0]["rival"],
            **{k: int(a.sum()) for k, a in counts.items()},
            n=n * TOTAL,
            delta=delta[0],
            ci=np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        )
        print(tag, stats[tag], flush=True)
    save_json(ROOT / "window-discordance.json", stats)


if __name__ == "__main__":
    main()
