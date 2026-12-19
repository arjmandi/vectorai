"""Raw word windows graded against the source after selecting and reading a record."""

import re

import numpy as np
from qa_metrics import WIDTHS, metrics


def decoded(tok, ids):
    return tok.decode(ids.tolist(), skip_special_tokens=False)


def limits(text, anchor):
    """Nested whitespace-word ranges with punctuation and interior whitespace preserved."""
    words = list(re.finditer(r"\S+", text))
    right = np.asarray([m.end() for m in words])
    center = int(right.searchsorted(anchor, side="right"))
    out = []
    for size in WIDTHS:
        if len(words) < size or center == len(words):
            out.append(None)
            continue
        start = max(0, min(center - size // 2, len(words) - size))
        out.append((words[start].start(), words[start + size - 1].end()))
    return out


def windows(tok, ids, i):
    text = decoded(tok, ids)
    anchor = len(decoded(tok, ids[:i]))
    return [(None if bounds is None else text[slice(*bounds)]) for bounds in limits(text, anchor)]


def score(doc, tok, ids, positions):
    summary, trace = metrics(doc, tok, ids, positions, True)
    assert decoded(tok, doc.ids) == doc.text
    summary["exact_string"] = int(doc.text == decoded(tok, ids))
    kept = np.zeros(len(WIDTHS), int)
    counts = np.zeros(len(WIDTHS), int)
    for r, (a, _b) in zip(trace, positions, strict=True):
        pred = windows(tok, ids, a)
        truth = windows(tok, doc.ids, a)
        present = np.asarray([v is not None for v in truth])
        good = [
            int(v is not None and r["verified"] and v == w)
            for v, w in zip(pred, truth, strict=True)
        ]
        r.update(levels=good)
        counts += present
        kept += good
    for i, k in enumerate(WIDTHS):
        summary[f"raw_{k}"] = int(kept[i])
        summary[f"possible_at_guess_{k}"] = int(counts[i])
    return dict(**summary, trace=trace)
