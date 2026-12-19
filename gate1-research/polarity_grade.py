"""Re-read both sign allocations in an isolated process and count collateral errors."""

import csv
import json
from time import perf_counter as clock

import numpy as np
from counter_data import split
from counter_reader import METHODS
from polarity_fit import CAP, DEST, MODES
from polarity_probe import grades
from polarity_wire import WORDS, marker, original
from public_worker import worker
from qa_report import draws, gain
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import digest, save_csv, save_json, verify

MODULES = ("angular_planes", "angular_wire", "counter_reader", "polarity_wire", "polarity_reader")


def evaluate(fit, docs, spec, tok, client):
    neg = marker(tok)
    assert list(WORDS) == fit["words"] and CAP == fit["cap"]
    results = []
    changes = []
    for row in fit["rows"]:
        i, side = row["i"], row["side"]
        raw = docs[i][int(side == "after")]
        assert row["uid"] == raw.uid and row["n"] == len(raw.ids)
        folder = DEST / f"{i:02}-{side}"
        a = verify(folder / "original", row["original"]).read_bytes()
        for method in MODES:
            assert method in METHODS
            path = folder / ("old-" + method)
            path.write_bytes(original(a, method))
            outputs = []
            for kind, filename, sha in (
                ("original", path, digest(path)),
                ("repaired", folder / method, row["files"][method]),
            ):
                w = verify(filename, sha).read_bytes()
                assert len(w) == CAP
                start = clock()
                out = client.ask(w, [])
                elapsed = clock() - start
                guess = out["ids"]
                assert guess.shape == raw.ids.shape
                outputs.append(guess)
                stats = grades(guess, raw.ids, neg, spec[i]["positions"])
                results.append(
                    dict(
                        i=i,
                        side=side,
                        method=method,
                        kind=kind,
                        **stats,
                        sha256=sha,
                        cap=CAP,
                        read_s=float(out["read_s"]),
                        solve_s=float(out["solve_s"]),
                        wall_s=elapsed,
                        peak=int(out["peak"]),
                        calls=int(out["calls"]),
                        discarded=int(out["discarded"]),
                        conflicts=int(out["conflicts"]),
                    )
                )
            before, after = outputs
            for j in np.flatnonzero(before != after):
                changes.append(
                    dict(
                        i=i,
                        side=side,
                        method=method,
                        j=int(j),
                        source=decoded(tok, raw.ids[j : j + 1])[:20],
                        before=decoded(tok, before[j : j + 1])[:20],
                        after=decoded(tok, after[j : j + 1])[:20],
                        gained=int(raw.ids[j] == after[j]),
                        lost=int(raw.ids[j] == before[j]),
                    )
                )
        print(i, side, flush=True)
    return results, changes


def report(rows):
    with (ROOT / "counter-stage-modes.csv").open() as f:
        baseline = {
            (int(r["i"]), r["method"]): int(r["correct"])
            for r in csv.DictReader(f)
            if int(r["cap"]) == CAP
        }
    for (i, k), right in baseline.items():
        if k in MODES:
            assert (
                sum(
                    r["correct"]
                    for r in rows
                    if r["i"] == i and r["method"] == k and r["kind"] == "original"
                )
                == right
            )
    out = []
    tests = []
    w = draws(np.arange(7), 25311)
    for kind in ("original", "repaired"):
        rates = {"correct": {}, "polarity": {}}
        for m in MODES:
            items = [r for r in rows if r["method"] == m and r["kind"] == kind]
            assert len(items) == 14

            def col(k, items=items):
                assert [v["i"] for v in items] == list(np.repeat(np.arange(7), 2))
                return np.array([v[k] for v in items]).reshape(7, 2).sum(1)

            n = w @ col("n")
            rates["correct"][m] = 100 * (w @ col("correct")) / n
            rates["polarity"][m] = 100 * (1 - w @ (col("added") + col("lost")) / n)
            out.append(
                dict(
                    kind=kind,
                    method=m,
                    **{
                        k: int(col(k).sum())
                        for k in (
                            "n",
                            "correct",
                            "required",
                            "kept",
                            "lost",
                            "added",
                            "alternative",
                            "edited",
                            "discarded",
                            "conflicts",
                        )
                    },
                    read_s=sum(a["read_s"] for a in items),
                    peak=max(a["peak"] for a in items),
                )
            )
        for key, vals in rates.items():
            tests.append(dict(kind=kind, metric=key, **gain(vals, "field", MODES[:-1], 1, 4)))
    return out, tests


def main():
    start = clock()
    fit = json.loads((ROOT / "polarity-fit.json").read_text())
    tok = checked()
    sets, spec = split(tok)
    with worker(MODULES, "polarity_reader") as client:
        rows, changes = evaluate(fit, sets["dev"], spec["dev"]["rows"], tok, client)
    summary, tests = report(rows)
    save_csv(ROOT / "polarity-reads.csv", rows)
    save_csv(ROOT / "polarity-summary.csv", summary)
    save_csv(ROOT / "polarity-checks.csv", tests)
    save_json(ROOT / "polarity-changes.json", dict(changes=changes, elapsed_s=clock() - start))


if __name__ == "__main__":
    main()
