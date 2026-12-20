"""Additional nested verbatim windows at the original and the structured responses."""

from time import perf_counter as clock

import numpy as np
from drop_grade import boundaries, zoom_ranges
from hop_grade import prompts, result, support
from qa_metrics import WIDTHS
from surface_grade import decoded
from turn_write import sq


def enlarged(tok, raw, ids, coords, truth):
    record = result(tok, raw, ids, coords, truth)
    left, right = decoded(tok, raw), decoded(tok, ids)
    for t in record["trace"]:
        a, b = t["a"], t["b"]
        hit = [0] * len(WIDTHS)
        if t["verified"]:
            x = zoom_ranges(left, *boundaries(tok, raw, a, b))
            y = zoom_ranges(right, *boundaries(tok, ids, a, b))
            tests = [
                int(i is not None and j is not None and left[slice(*i)] == right[slice(*j)])
                for i, j in zip(x, y, strict=True)
            ]
            hit = np.minimum.accumulate(tests).tolist()
        t["levels"] = hit
    for j, k in enumerate(WIDTHS):
        record[f"step_{k}"] = sum(t["levels"][j] for t in record["trace"][1:])
        record[f"original_{k}"] = record["trace"][0]["levels"][j]
    return record


def check_nested(row):
    for t in row["trace"]:
        z = [t["verified"], *t["levels"]]
        if len(z) != 4 or z != sorted(z, reverse=True) or not set(z) <= {0, 1}:
            raise ValueError("Invalid nested windows")
    for j, k in enumerate(WIDTHS):
        if (
            row[f"step_{k}"] != sum(t["levels"][j] for t in row["trace"][1:])
            or row[f"original_{k}"] != row["trace"][0]["levels"][j]
        ):
            raise ValueError("Wrong nested count")


def measure(actual, raw, doc, tok, pkt, c):
    words = prompts(doc)
    t = clock()
    res = c.ask(pkt, words)
    wall = clock() - t
    if actual.shape != res["y"].shape or not np.isfinite(res["y"]).all():
        raise ValueError("Invalid lift")
    ids = res["ids"]
    truth = support(tok, raw, doc)
    score = enlarged(tok, raw, ids, res["positions"], truth)
    first = res["first"]
    if len(first):
        score.update(first=int((first == raw).sum()), lift_change=int((first != ids).sum()))
    else:
        score.update(first=-1, lift_change=-1)
    return dict(
        **score,
        sse=sq(actual - res["y"]),
        wall_s=wall,
        **{k: float(res[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")},
        **{k: int(res[k]) for k in ("peak", "calls", "feasible")},
    )
