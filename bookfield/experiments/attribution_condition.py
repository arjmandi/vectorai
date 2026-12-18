"""Grade the decoder stability test after both titles have been read."""

import sys

import numpy as np
from tokenizers import Tokenizer

from src.values import load_values

from .attribution import NEGATION, check, get, passage_masks, report, verify_plan
from .attribution_grade import add_both, pairtable
from .common import BOOKS, OUT

PAIRS = (
    ("field_saved_direct", "direct_saved_direct"),
    ("analytic_saved_direct", "direct_saved_direct"),
    ("field_stable_direct", "direct_stable_direct"),
    ("analytic_stable_direct", "direct_stable_direct"),
    ("field_stable_direct", "analytic_stable_direct"),
    ("field_stable_zero", "analytic_stable_zero"),
    ("analytic_stable_zero", "direct_stable_zero"),
    ("field_stable_zero", "direct_stable_zero"),
    ("field_stable_zero", "field_stable_direct"),
    ("analytic_stable_zero", "analytic_stable_direct"),
    ("direct_stable_zero", "direct_stable_direct"),
    *(
        (f"{m}_stable_{i}", f"{m}_saved_{i}")
        for m in ("field", "analytic", "direct")
        for i in ("direct", "zero")
    ),
)


def run(mode):
    verify_plan()
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    neg = [tok.token_to_id(t) for t in NEGATION]
    tables, pairs, details = {}, [], []
    for b in BOOKS:
        tables[b] = {}
        data = get("precision_" + b)
        ref = get("cross_" + b)
        check(len(data) == 12)
        truth, offsets = load_values(b)
        for tag, pred in data.items():
            train, precision, shift = tag.split("_")
            old = ref[f"{train}_{shift}"]
            if precision == "saved":
                check(np.array_equal(pred, old), b, tag)
            m = passage_masks(pred, truth, offsets, neg)
            tables[b][tag] = m
            details.append(
                dict(
                    method=tag,
                    book=b,
                    n=len(truth),
                    correct=int(m["tokens"].sum()),
                    negative=int(m["target"].sum()),
                    kept=int(m["tokens"][m["target"]].sum()),
                    added=int(m["inserted"].sum()),
                    passages=len(offsets) - 1,
                    intact=int(m["clean"].sum()),
                    negative_clean=int(m["negative_clean"].sum()),
                    changed=int(np.sum(pred != old)),
                )
            )
    for metric in ("tokens", "negative", "clean", "negative_clean"):
        values = {
            b: {
                tag: (m["tokens"][m["target"]] if metric == "negative" else m[metric])
                for tag, m in tables[b].items()
            }
            for b in BOOKS
        }
        pairtable(pairs, "precision", metric, PAIRS, values)
    report("precision", add_both(details, "method"), mode)
    report("precision_pairs", pairs, mode)
    print(mode, len(details), "probe comparisons", len(pairs), "paired contrasts")


if __name__ == "__main__":
    run(sys.argv[1])
