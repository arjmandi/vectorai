"""Grade the frozen screens. The only fitting here is choosing a price on development."""

import csv
import json
import sys

import numpy as np

from experiments.sole_read import DEST, METHODS, WEIGHTS, digest, write
from src.clause_data import CACHE, RESULTS, ROOT, read
from src.sheet_controls import CAPS
from src.sheet_grade import ballots
from src.sole_score import audit, choose, reliability, report

SPLIT = "split_refill_reverse"
OLD = ("joint", SPLIT)


def development(names, x, n):
    rates = x.mean(axis=2).sum(0)[:, :3] / n.sum(0)[:3]
    refs = rates[:2]
    selected = {}
    for family in METHODS:
        ids = [names.index(f"{family}_{v:g}") for v in WEIGHTS]
        selected[family] = WEIGHTS[choose(rates[ids], WEIGHTS, refs)]
    p = np.arange(101)[:, None] / 100
    mix = p * refs[0] + (1 - p) * refs[1]
    selected["mix"] = choose(mix, p[:, 0], refs) / 100
    return selected


def clean_subset(doc):
    with (RESULTS / "clean_overlap.csv").open() as f:
        flags = {str(t["doc"]): int(t["clean"]) for t in csv.DictReader(f)}
    return np.array([bool(flags[str(i)]) for i in doc.identifiers])


def evaluate(part, model):
    if part not in ("dev", "test") or (part == "dev" and model != "shared"):
        raise ValueError("Check evaluation stage")
    book = read(part)
    tag = f"{model}_{part}"
    source = CACHE / f"sole_{tag}.npz"
    with np.load(source) as x:
        scores, new, menu = x["unique"], x["displays"], x["names"].tolist()
    with np.load(CACHE / f"calibrated-{model}-{part}.npz") as x:
        guess = x["guess"]
    direct = json.loads((ROOT / "output" / "sheet" / f"{model}.json").read_bytes())["direct"]
    old = list(dict.fromkeys((*OLD, direct, "joint_off")))
    with np.load(CACHE / "menu" / f"{model}-{part}.npz") as x:
        baseline = x["displays"][[x["methods"].tolist().index(m) for m in old]]
    names = [*old, *menu]
    displays = np.concatenate((baseline, new))
    if (displays[:, :-1] & ~displays[:, 1:]).any():
        raise ValueError("At least one earlier quotation was lost")
    gold = book.marks(release=part == "test")
    obs = []
    for i, r in enumerate(book.rows):
        if (displays[:, :, r] @ book.words[r] > CAPS).any():
            raise ValueError("Cap exceeded")
        obs.append(audit(gold.marked[r], gold.tag[i], guess[i], book.cues[r], displays[:, :, r]))
    n, x, private = map(np.stack, zip(*obs, strict=True))
    with np.load(RESULTS / f"sheet_marks_{tag}.npz") as data:
        refs = data["groups"][:, [data["methods"].tolist().index(j) for j in old]]
        np.testing.assert_array_equal(x[:, : len(old), :, [0, 3, 1, 4, 5]], refs)
    mention = gold.tag > 0
    observed = private[mention]
    if part == "dev":
        choice = development(names, x, n)
        freq = float(observed.mean())
    else:
        lock = json.loads(DEST.read_bytes())
        choice, freq = lock["choice"], lock["frequency"]
    p = choice["mix"]
    mix = x[:, 0] * p + x[:, 1] * (1 - p)
    x = np.concatenate([x, mix[:, None]], axis=1)
    names.append("mix")
    comparisons = []
    if part == "test":
        main = f"path_{choice['path']:g}"
        comp = [f"{k}_{choice[k]:g}" for k in METHODS[1:]]
        comparisons = list(
            dict.fromkeys(
                [(main, c) for c in [*old, *comp, "mix"]]
                + [(m, c) for m in menu + ["mix"] for c in OLD]
            )
        )
    out, delta = report(n, x, names, ballots(len(book)), CAPS, comparisons, "all")
    if part == "test":
        flags = clean_subset(book)
        rows, diff = report(
            n[flags], x[flags], names, ballots(int(flags.sum())), CAPS, comparisons, "clean"
        )
        out.extend(rows)
        delta.extend(diff)
        write(f"sole_diff_{tag}", delta)
    brier = list(reliability(np.full(len(observed), freq), observed, "constant"))
    for j in (0, 2):
        brier.extend(reliability(scores[:, j][mention], observed, METHODS[j]))
    write(f"sole_brier_{tag}", brier)
    write(f"sole_scores_{tag}", out)
    if part == "dev":
        DEST.write_text(
            json.dumps(
                dict(
                    choice=choice,
                    frequency=freq,
                    source=digest(RESULTS / f"sole_scores_{tag}.csv"),
                    displays=digest(source),
                ),
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        print(choice, flush=True)
    print(tag, len(out), len(delta), flush=True)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
