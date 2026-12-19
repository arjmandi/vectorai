"""Grade the probe interventions only after both titles have predictions."""

import sys
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from src.values import load_values

from .attribution import NEGATION, check, get, passage_masks, report, verify_plan
from .attribution_grade import add_both, pairtable
from .common import BOOKS, OUT

PAIRS = (
    ("field_direct", "direct_direct"),
    ("analytic_direct", "direct_direct"),
    ("field_direct", "analytic_direct"),
    ("field_field", "analytic_analytic"),
    ("field_direct", "field_field"),
    ("analytic_direct", "analytic_analytic"),
    ("direct_direct", "direct_field"),
    ("direct_centered", "direct_direct"),
    ("field_zero", "field_direct"),
    ("direct_zero", "direct_direct"),
    ("analytic_zero", "analytic_direct"),
    ("field_mean", "field_direct"),
    ("field_units", "field_direct"),
    ("analytic_units", "analytic_direct"),
    ("field_direct", "direct_zero"),
)


def run(mode):
    verify_plan()
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    neg = [tok.token_to_id(t) for t in NEGATION]
    tables, pairs, details, confusions = {}, [], [], []
    weights = get("training_controls")
    check(np.array_equal(weights["replica"], weights["field"]))
    check(np.array_equal(weights["field"], np.load(OUT / "probe.npy")))
    for b in BOOKS:
        tables[b] = {}
        data = get("cross_" + b)
        ref = get("words_" + b)
        for t, k in (
            ("field_field", "learned33"),
            ("direct_direct", "identity"),
            ("field_direct", "frozen"),
            ("field_analytic", "equilibrium"),
        ):
            check(np.array_equal(data[t], ref[k]), b, t)
        truth, offsets = load_values(b)
        for tag, pred in data.items():
            m = passage_masks(pred, truth, offsets, neg)
            tables[b][tag] = m
            errors = Counter(
                (tok.id_to_token(int(truth[j])), tok.id_to_token(int(pred[j])))
                for j in np.flatnonzero(m["inserted"])
            )
            for (s, t), n in sorted(errors.items(), key=lambda row: (-row[1], row[0])):
                confusions.append(dict(book=b, method=tag, source=s, decoded=t, count=n))
            details.append(
                dict(
                    method=tag,
                    book=b,
                    n=len(truth),
                    correct=int(m["tokens"].sum()),
                    negative=int(m["target"].sum()),
                    kept=int(m["tokens"][m["target"]].sum()),
                    added=int(m["inserted"].sum()),
                    ever_to_never=errors[("ever", "never")],
                    passages=len(offsets) - 1,
                    intact=int(m["clean"].sum()),
                    negative_clean=int(m["negative_clean"].sum()),
                    changed=int(np.sum(pred != data["field_direct"])),
                )
            )
        check(len(data) == 17)
    for metric in ("tokens", "negative", "clean", "negative_clean"):
        values = {
            b: {
                tag: (m["tokens"][m["target"]] if metric == "negative" else m[metric])
                for tag, m in tables[b].items()
            }
            for b in BOOKS
        }
        pairtable(pairs, "cross", metric, PAIRS, values)
    report("cross", add_both(details, "method"), mode)
    report("cross_pairs", pairs, mode)
    report("insertions", confusions, mode)
    print(mode, len(details), "probe comparisons", len(pairs), "paired contrasts")


if __name__ == "__main__":
    run(sys.argv[1])
