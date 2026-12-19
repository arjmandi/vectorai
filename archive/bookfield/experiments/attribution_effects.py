"""Grade the complete stable decoder matrix with fixed references."""

import sys

import numpy as np
from tokenizers import Tokenizer

from src.values import load_values

from .attribution import NEGATION, check, get, passage_masks, report, verify_plan
from .attribution_grade import add_both, pairtable
from .common import BOOKS, OUT

METHODS = ("direct", "analytic", "field")


def contrasts():
    pairs = []
    for offset in ("bias", "zero"):
        for train in METHODS:
            for a, b in (("field", "direct"), ("field", "analytic"), ("analytic", "direct")):
                pairs.append((f"{train}_{a}_{offset}", f"{train}_{b}_{offset}"))
        for a, b in (("field", "direct"), ("field", "analytic"), ("analytic", "direct")):
            pairs.append((f"{a}_{a}_{offset}", f"{b}_{b}_{offset}"))
    for train in METHODS:
        for reader in METHODS:
            pairs.append((f"{train}_{reader}_zero", f"{train}_{reader}_bias"))
    return pairs


def run(mode):
    verify_plan()
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    neg = [tok.token_to_id(t) for t in NEGATION]
    tables, pairs, details = {}, [], []
    for b in BOOKS:
        tables[b] = {}
        data = get("solver_" + b)
        ref = get("precision_" + b)
        check(len(data) == 18)
        truth, offsets = load_values(b)
        for tag, pred in data.items():
            train, reader, offset = tag.split("_")
            if reader == "direct":
                suffix = "direct" if offset == "bias" else "zero"
                check(np.array_equal(pred, ref[f"{train}_stable_{suffix}"]), b, tag)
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
        pairtable(pairs, "stable", metric, contrasts(), values)
    report("solver", add_both(details, "method"), mode)
    report("effects", pairs, mode)
    print(mode, len(details), "probe comparisons", len(pairs), "paired contrasts")


if __name__ == "__main__":
    run(sys.argv[1])
