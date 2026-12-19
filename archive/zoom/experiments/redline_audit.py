"""Trace surviving quotations independently of the supplied support numbering."""

import sys
from collections import Counter

import pandas as pd

from src.alter import family, keys, records
from src.fact_labels import match_triples
from src.fact_metrics import answer, grade
from src.follow import locations, views
from src.redline import Map
from src.two_sentences import metric
from src.twowiki import separated

from .alter_run import stream
from .common import write


def scored(info, before, after, change, ref, moved, new_key, raw):
    prior = metric({tuple(x) for x in before[2]}, ref)[0]
    target = {tuple(x) for x in after[2]}
    actual = metric(target, new_key)[0]
    correct = grade(answer(after[0]), answer(raw["answer"]))[0]
    locations(after, change.new)
    info.update(
        n=1, exact=correct, original=prior, published=actual, unchanged=int(before[0] == after[0])
    )
    try:
        shown = change.proof(before)
    except ValueError:
        info.update(unmapped=1)
    else:
        info.update(
            mapped=1,
            quotes=len(shown[1]),
            moved_quotes=sum(x[1] != y[1] for x, y in zip(before[1], shown[1], strict=True)),
            copy_published=metric(set(shown[2]), new_key)[0],
            same_claims=int(tuple(tuple(v) for v in after[1]) == shown[1]),
        )
        if moved is not None:
            v = metric(set(shown[2]), moved)[0]
            literal = {tuple(x) for x in before[2]} == ref
            if (set(shown[2]) == moved) != literal:
                raise ArithmeticError("Injective shift changed literal equality")
            names = {t for t, j in ref} | {t for t, j in before[2]}
            if v != prior and len({t.lower() for t in names}) == len(names):
                raise ArithmeticError("Metric changed without a title collision")
            info.update(preserved=1, copy_corrected=v, folded_change=int(v != prior))
    if moved is None:
        return
    alt = metric(target, moved)[0]
    info.update(
        comparable=1,
        published_same=actual,
        corrected=alt,
        restored=int(alt > actual),
        declined=int(alt < actual),
        changed_reference=int(moved != new_key),
        exact_corrected=correct * alt,
    )
    labels, _, _ = match_triples(change.new, moved, raw["evidences"])
    slots = locations(after, change.new)
    aligned = {t for t, r in slots} == {t for t, j in moved} and all(
        (j, a, b) in labels.get(role, ()) for role, occ in slots.items() for j, a, b, x in occ
    )
    info.update(aligned=int(aligned), aligned_correct=int(aligned) * correct)


def study(panel, old, tables):
    version = records(panel)
    counters = {"flow": Counter(), "local": Counter()}
    meta = Counter()
    for (raw, earlier, left, right), row, flow, local in zip(
        old, version, stream(panel, "flow"), stream(panel, "local"), strict=True
    ):
        q, new_key = separated(row)
        before, ref = earlier
        if (
            row["_id"] != raw["_id"]
            or row["answer"] != raw["answer"]
            or row["question"] != raw["question"]
        ):
            raise ValueError("Not a context change")
        after = views(q)
        change = Map.from_versions(before, after)
        try:
            actual = frozenset(change.moved(ref))
        except ValueError:
            actual = None
        meta.update(
            n=1,
            complete=int(change.covered()),
            titles=len(before),
            reference=len(ref),
            usable=int(actual is not None),
            moved=sum(v is not None and v > 0 for v in change.shifts.values()),
            failed=sum(v is None for v in change.shifts.values()),
        )
        for name, a, b in (("flow", left, flow), ("local", right, local)):
            scored(counters[name], a, b, change, ref, actual, new_key, raw)
    for name, c in counters.items():
        tables.append(dict(panel=panel, kind=family(panel), reader=name, **c))
    print(panel, meta["complete"], dict(counters["flow"]), flush=True)
    return dict(panel=panel, kind=family(panel), **meta)


def main(pilot):
    old = []
    for r, a, b in zip(
        records("clean"), stream("clean", "flow"), stream("clean", "local"), strict=True
    ):
        q, refs = separated(r)
        old.append((r, (views(q), refs), a, b))
    out = []
    panels = [k for k in keys("all") if k not in ("clean", "adver")]
    if pilot:
        panels = panels[:1]
    stats = [study(tag, old, out) for tag in panels]
    if not pilot:
        write("redline_pairs", stats)
        df = pd.DataFrame(out).fillna(0)
        df.to_csv("results/redline_audit.csv", index=False)
        df.groupby(["kind", "reader"]).sum(numeric_only=True).to_csv("results/redline_totals.csv")


if __name__ == "__main__":
    if sys.argv[1:] not in (["pilot"], ["all"]):
        raise ValueError("Select pilot or all")
    main(sys.argv[1] == "pilot")
