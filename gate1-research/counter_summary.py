"""Paired screen contrasts and the upper bound from identical fresh prompts."""

import json
from collections import Counter, defaultdict

import numpy as np
from counter_data import split
from counter_screen import MODES, RATES
from drop_data import align
from qa_report import draws, gain
from surface_fit import ROOT, checked

from common import save_csv, save_json


def cap(qs):
    tally = defaultdict(Counter)
    for a, b in qs:
        assert a["question"] == b["question"] and len(a["spans"]) == len(b["spans"]) == 1
        tally[a["question"]][(a["spans"][0], b["spans"][0])] += 1
    return dict(
        total=sum(s.total() for s in tally.values()),
        prompts=len(tally),
        conflicts=sum(len(s) > 1 for s in tally.values()),
        possible=sum(max(s.values()) for s in tally.values()),
    )


def main():
    tok = checked()
    sets, info = split(tok)
    ceiling = {}
    for k, docs in sets.items():
        rows = []
        for a, b in docs:
            rows.append(
                cap(zip(align(tok, a).question_rows, align(tok, b).question_rows, strict=True))
            )
        ceiling[k] = dict(rows=rows, **{j: sum(r[j] for r in rows) for j in rows[0]})
    save_json(ROOT / "counter-prompt-ceiling.json", ceiling)
    data = json.loads((ROOT / "counter-screen.json").read_text())
    scores = []
    tests = []
    rates = []
    for c in RATES:
        seq = [r for r in data["records"] if r["cap"] == c]
        assert len(seq) == len(sets["dev"])
        for i, r in enumerate(seq):
            assert r["i"] == i and r["n"] == info["dev"]["rows"][i]["n"]
        w = draws(np.arange(len(seq)), 35192 + c)
        n = w @ np.array([2 * r["n"] for r in seq])
        m = w @ np.array([r["total"] for r in seq])
        members = [r[k] for r in seq for k in ("before", "after")]
        diag = [z for t in members for z in t["diagnostics"]]
        rates.append(
            dict(
                cap=c,
                records=len(members),
                sites=len(diag),
                same_region=sum(r["same_regions"] for r in seq),
                same_observations=sum(r["same_probes"] for r in seq),
                signs=sum(t["rate"]["signs"] for t in members),
                regions=sum(t["rate"]["regions"] for t in members),
                unique_compatible=sum(d["compatible"] == 1 and d["fit"] == 1 for d in diag),
                changed_signs=sum(d["signs"] for d in diag),
                inverse_errors=sum(t["inverse_errors"] for t in members),
                outside=sum(t["outside"] for t in members),
            )
        )
        correct = {}
        changed = {}
        for method in MODES:
            errors = np.array([r["positions"][method]["errors"] for r in seq])
            edits = np.array([r["positions"][method]["changed_both"] for r in seq])
            correct[method] = 100 * (1 - w @ errors / n)
            changed[method] = 100 * (w @ edits / m)
            scores.append(
                dict(
                    cap=c,
                    method=method,
                    positions=int(n[0]),
                    correct=int(n[0] - errors.sum()),
                    paired=int(m[0]),
                    both=int(edits.sum()),
                    exact_pairs=int((errors == 0).sum()),
                    seconds=sum(t["outcomes"][method]["solve_s"] for t in members),
                )
            )
        for key, vals in (("initial", correct), ("changes", changed)):
            tests.append(
                dict(
                    cap=c,
                    metric=key,
                    **gain(vals, "field", [m for m in MODES if m != "field"], 1, 4),
                )
            )
    save_csv(ROOT / "counter-screen.csv", scores)
    save_csv(ROOT / "counter-screen-tests.csv", tests)
    save_csv(ROOT / "counter-screen-signs.csv", rates)


if __name__ == "__main__":
    main()
