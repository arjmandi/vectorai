"""Grade only after reading. Keep all questions including malformed or ambiguous annotations."""

import re
import string
from collections import Counter

import numpy as np


def canonical(txt):
    clean = "".join(c for c in txt.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def f1(g, p):
    overlap = sum((Counter(g) & Counter(p)).values())
    if not g or not p:
        return float(g == p)
    return 2 * overlap / (len(g) + len(p))


def question_counts(doc, tok, ids, coords, traces=False):
    totals = Counter(nq=len(coords), located=0, exact=0, verbatim=0, verified=0, f1=0.0, missing=0)
    examples = []
    for q, (i, j) in zip(doc.question_rows, coords, strict=True):
        assert 0 <= i < j <= len(doc.ids)
        pred = tok.decode(ids[i:j].tolist(), skip_special_tokens=False)
        ans = canonical(pred)
        allowed = [canonical(x) for x in q["answers"]]
        em = int(ans in allowed)
        pos = int((i, j) in q["spans"])
        lex = int(np.array_equal(ids[i:j], doc.ids[i:j]))
        totals.update(
            located=pos,
            exact=em,
            verbatim=lex,
            verified=em * pos * lex,
            missing=int(not q["spans"]),
            f1=max((f1(a, ans) for a in allowed), default=0.0),
        )
        if traces:
            examples.append(
                dict(
                    qid=q["qid"],
                    range=[int(i), int(j)],
                    exact=em,
                    located=pos,
                    correct_surface=lex,
                    verified=em * pos * lex,
                )
            )
    return dict(totals), examples


def metrics(doc, tok, ids, coords, traces=False):
    info, examples = question_counts(doc, tok, ids, coords, traces)
    right = ids == doc.ids
    info.update(tokens=len(ids), top1=int(right.sum()), exact_document=int(right.all()))
    return info, examples


WIDTHS = (48, 112, 224)


def word_flags(tok):
    """Count alphanumeric word starts, excluding wordpiece continuations."""
    vocab = [tok.id_to_token(i) for i in range(tok.get_vocab_size())]
    return np.array([not v.startswith("##") and any(ch.isalnum() for ch in v) for v in vocab], bool)


def interval(starts, n, anchor, k):
    if len(starts) < k:
        return None
    left = int(np.searchsorted(starts, anchor, side="right")) - 1
    begin = max(0, min(left - k // 2, len(starts) - k))
    end = begin + k
    return (int(starts[begin]), int(starts[end]) if end < len(starts) else n)


def zoom(doc, tok, flags, ids, coords, traces):
    """The reader predicts the entire normalized passage. The grader scores nested views."""
    predicted = np.flatnonzero(flags[ids])
    gold = np.flatnonzero(flags[doc.ids])
    offsets = tok.encode(doc.text, add_special_tokens=False).offsets
    counts = {f"{kind}_{k}": 0 for k in WIDTHS for kind in ("eligible", "zoom", "surface")}
    for a, (i, j) in zip(traces, coords, strict=True):
        levels = []
        for k in WIDTHS:
            true = interval(gold, len(doc.ids), i, k)
            estimated = interval(predicted, len(ids), i, k)
            if true is not None:
                counts[f"eligible_{k}"] += 1
            if (
                true is None
                or true != estimated
                or not a["verified"]
                or not true[0] <= i < j <= true[1]
            ):
                levels.append(0)
                continue
            start, end = true
            if not np.array_equal(doc.ids[start:end], ids[start:end]):
                levels.append(0)
                continue
            counts[f"zoom_{k}"] += 1
            original = doc.text[offsets[start][0] : offsets[end - 1][1]]
            raw = int(original == tok.decode(ids[start:end].tolist(), skip_special_tokens=False))
            counts[f"surface_{k}"] += raw
            levels.append(1 + raw)
        a["levels"] = levels
    return counts
