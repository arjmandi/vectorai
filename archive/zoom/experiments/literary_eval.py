"""Search whole novels with a frozen encoder, compare fusions and report pool ceilings."""

import json
import sys
import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.contexts import deposit, diverse, interleave, interpolate, normal, profiles
from .common import bootstrap, write
from .relic_eval import evaluate, loaded, ranked
from .relic_data import books

BUDGETS = (1, 3, 5, 8, 12, 16, 24, 32, 40, 80)


def retrieve(split, p, raw):
    prior = ranked(raw, json.loads((OUT / "letters.json").read_text()))
    saved = {
        "lexical": np.take_along_axis(p.ids, np.argsort(-prior, 1, kind="stable"), 1).astype("i")
    }

    def put(tag, ix, out):
        if tag not in saved:
            saved[tag] = np.zeros((len(p.rows), out.shape[1]), "i")
        saved[tag][ix] = out

    for book in np.unique(p.group):
        ix = np.flatnonzero(p.group == book)
        with np.load(CACHE / f"literary_raw_{split}_{book}.npz") as q:
            assert np.array_equal(q["rows"], p.rows[ix])
            y = q["score"]
            pos = q["start"] + 2
        n = int(p.n[ix[0]])
        assert pos[0] == 2 and pos[-1] == n - 3
        hints = deposit(p.ids[ix], prior[ix], n)
        for tag, z in profiles(y):
            put(tag, ix, diverse(pos, z, 80, 0))
            if tag not in ("near", "direct", "transport", "reversed", "broad"):
                continue
            put(tag + "_spread", ix, diverse(pos, z, 100, 2))
            centers, base = interpolate(pos, z)
            base = normal(base)
            for mix in (0.25, 0.5, 1.0, 2.0, 4.0):
                fused = base + mix * hints
                put(tag + f"_mix{mix:g}", ix, diverse(centers, fused, 100, 2))
        print("searched", book, len(ix), flush=True)
    for tag in ("direct_spread", "transport_spread", "near_spread"):
        for reverse in (False, True):
            # Include a long tail from a uniform lexical lattice if two lists have near duplicates.
            # Only actual ranked locations are passed to the union.
            first, second = saved[tag][:, :80], saved["lexical"]
            if reverse:
                first, second = second, first
            try:
                pair = interleave(first, second, 80)
            except ValueError:
                first, second = saved[tag], np.pad(saved["lexical"], ((0, 0), (0, 20)), mode="edge")
                if reverse:
                    first, second = second, first
                pair = interleave(first, second, 80)
            saved[tag + ("_lexfirst" if reverse else "_union")] = pair
    return saved


def evaluate_pool(split):
    p, raw = loaded(split)
    results = retrieve(split, p, raw)
    measures = []
    scores = {}
    for tag, ids in results.items():
        hit, r, f = p.outcome(ids, 5)
        coverage = np.maximum.accumulate(hit, axis=1)
        scores[tag] = coverage.astype(float)
        for k in BUDGETS:
            measures.append(
                dict(
                    method=tag,
                    k=k,
                    full=coverage[:, k - 1].mean(),
                    recall=r[:, :k].max(1).mean(),
                    sentence_f1=f[:, :k].max(1).mean(),
                )
            )
    key = OUT / "literary_choices.json"
    if split == "val":
        choices = {
            str(k): max(
                results, key=lambda t: (scores[t][:, k - 1].mean(), scores[t][:, :k].mean())
            )
            for k in BUDGETS
        }
        key.write_text(json.dumps(choices, indent=2) + "\n")
    choices = json.loads(key.read_text())
    baseline = "lexical"
    pairs = []
    for k in BUDGETS:
        tag = choices[str(k)]
        for control in [baseline, "direct", "direct_spread", "transport_spread", "reversed_spread"]:
            for name in dict.fromkeys((tag, "transport", "transport_spread")):
                if name == control:
                    continue
                dx = scores[name][:, k - 1] - scores[control][:, k - 1]
                d, lo, hi = bootstrap(dx, p.group)
                pairs.append(dict(method=name, control=control, k=k, delta=d, lo=lo, hi=hi))
        print(
            split,
            k,
            tag,
            round(scores[tag][:, k - 1].mean(), 4),
            "lexical",
            round(scores[baseline][:, k - 1].mean(), 4),
            flush=True,
        )
    root = "literary_" + split
    write(root, measures)
    write(root + "_difference", pairs)
    np.savez_compressed(RESULTS / (root + ".npz"), rows=p.rows, **results)
    if split == "test":
        novels = books()
        alltext = []
        for tag, x in results.items():
            vals, _, _ = evaluate(p, novels, x[:, 0], 5)
            alltext.append(dict(method=tag, **{k: v.mean() for k, v in vals.items()}))
        write(root + "_quote", alltext)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        evaluate_pool(job)
