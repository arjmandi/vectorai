"""Verify answer positions, source spelling, and a nested literal zoom containing the answer."""

import re

import numpy as np
from qa_metrics import WIDTHS, metrics


def zoom_ranges(text, a, b):
    if not 0 <= a < b <= len(text):
        return [None] * len(WIDTHS)
    words = list(re.finditer(r"\S+", text))
    first = next((i for i, w in enumerate(words) if w.end() > a), len(words))
    last = next((i for i, w in enumerate(words) if w.start() >= b), len(words))
    if first >= last:
        return [None] * len(WIDTHS)
    center = (first + last - 1) // 2
    bounds = []
    for k in WIDTHS:
        if len(words) < k or last - first > k:
            bounds.append(None)
            continue
        start = max(0, min(center - k // 2, len(words) - k))
        start = max(last - k, min(start, first))
        bounds.append((words[start].start(), words[start + k - 1].end()))
    return bounds


def boundaries(tok, ids, start, stop):
    def prefix(k):
        return tok.decode(ids[:k].tolist(), skip_special_tokens=False)

    return len(prefix(start)), len(prefix(stop))


def grade(doc, tok, ids, positions, *, details=True):
    summary, trace = metrics(doc, tok, ids, positions, True)
    y = tok.decode(ids.tolist(), skip_special_tokens=False)
    truth = doc.text
    assert tok.decode(doc.ids.tolist(), skip_special_tokens=False) == truth
    summary["exact_string"] = int(y == truth)
    restored = np.zeros(len(WIDTHS), int)
    for r, (a, b) in zip(trace, positions, strict=True):
        levels = [0] * len(WIDTHS)
        if r["verified"]:
            target = zoom_ranges(truth, *boundaries(tok, doc.ids, a, b))
            proposed = zoom_ranges(y, *boundaries(tok, ids, a, b))
            levels = [
                int(
                    left is not None
                    and right is not None
                    and truth[slice(*left)] == y[slice(*right)]
                )
                for left, right in zip(target, proposed, strict=True)
            ]
            # A larger successful view must preserve every smaller view.
            levels = np.minimum.accumulate(levels).tolist()
            restored += levels
        r["levels"] = levels
    for i, k in enumerate(WIDTHS):
        summary[f"raw_{k}"] = int(restored[i])
    return dict(**summary, trace=trace) if details else summary
