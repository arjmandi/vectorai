"""MuSiQue-Ans grader. Support indices and answer strings never enter a read."""

import re

import numpy as np
from hop_inventory import document
from qa_metrics import canonical, f1
from surface_grade import decoded


def prompts(r):
    return [r["question"], *[x["question"] for x in r["question_decomposition"]]]


def positions(offsets, a, b):
    if not 0 <= a < b:
        raise ValueError("Empty annotated text")
    left = int(offsets[:, 1].searchsorted(a, side="right"))
    right = int(offsets[:, 0].searchsorted(b, side="left"))
    if not 0 <= left < right <= len(offsets):
        raise ValueError("Unavailable interval")
    return left, right


def support(tok, raw, r):
    text = document(r)
    code = tok.encode(text, add_special_tokens=False)
    if not np.array_equal(raw, code.ids):
        raise ValueError("Changed tokenizer")
    offsets = np.array(code.offsets)
    if (np.diff(offsets, axis=0) < 0).any():
        raise ValueError("Nonmonotone offsets")
    spans = []
    start = 0
    for p in r["paragraphs"]:
        part = p["title"] + "\n" + p["paragraph_text"]
        end = start + len(part)
        assert text[start:end] == part
        spans.append((start, end))
        start = end + 2
    pieces = []
    for step in r["question_decomposition"]:
        start, end = spans[step["paragraph_support_idx"]]
        lo, hi = positions(offsets, start, end)
        answer = step["answer"]
        exact = []
        for match in re.finditer(re.escape(answer), text[start:end]):
            a, b = positions(offsets, start + match.start(), start + match.end())
            if decoded(tok, raw[a:b]).strip() == answer.strip():
                exact.append((a, b))
        pieces.append(dict(answer=answer, lo=lo, hi=hi, exact=exact))
    if r["answer"] != pieces[-1]["answer"]:
        raise ValueError("Wrong last step")
    return [pieces[-1], *pieces]


def result(tok, raw, ids, coords, truth):
    if len(raw) != len(ids) or len(coords) != len(truth):
        raise ValueError("Mismatched positions")
    same = raw == ids
    examples = []
    for (a, b), ans in zip(coords, truth, strict=True):
        a, b = int(a), int(b)
        if (a, b) != (-1, -1) and not 0 <= a < b <= len(ids):
            raise ValueError("Invalid answer")
        text = decoded(tok, ids[a:b]).strip() if a >= 0 else ""
        required = ans["answer"].strip()
        lo, hi = ans["lo"], ans["hi"]

        def retained(x, y, lo=lo, hi=hi):
            return bool(same[max(lo, x - 8) : min(hi, y + 8)].all())

        ok = int(a >= lo and b <= hi)
        exact = int(text == required)
        located = int((a, b) in ans["exact"])
        verified = int(bool(exact and located and retained(a, b)))
        examples.append(
            dict(
                a=a,
                b=b,
                truth=required[:60],
                predicted=text[:60],
                support=[lo, hi],
                possible=int(bool(ans["exact"])),
                normalized=int(canonical(text) == canonical(required)),
                token_f1=f1(canonical(required), canonical(text)),
                in_paragraph=ok,
                located=located,
                exact=exact,
                verified=verified,
                evidence=int(any(retained(x, y) for x, y in ans["exact"])),
                whole=int(same[lo:hi].all()),
            )
        )
    chain = examples[1:]
    return dict(
        correct=int(same.sum()),
        pieces=len(raw),
        n_steps=len(chain),
        original=examples[0]["verified"],
        last=chain[-1]["verified"],
        chain=int(all(x["verified"] for x in chain)),
        steps=sum(x["verified"] for x in chain),
        possible=sum(x["possible"] for x in chain),
        supports=sum(x["evidence"] for x in chain),
        all_supports=int(all(x["evidence"] for x in chain)),
        whole_chain=int(all(x["whole"] for x in chain)),
        trace=examples,
    )
