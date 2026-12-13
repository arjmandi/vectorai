"""Exploratory short-answer matching. Token overlap is a descriptive lower-level metric."""

import json
import re
from collections import Counter

import numpy as np

from .common import BOOKS, DATA, RESULTS, labels, write


def normalize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ("a", "an", "the")]


def score(pred, ref):
    p = normalize(pred)
    g = normalize(ref)
    both = sum((Counter(p) & Counter(g)).values())
    return int(p == g), 2 * both / (len(p) + len(g)) if p or g else 1.0


def main():
    pp = json.loads((DATA / "qa_prompts.json").read_text())
    out = json.loads((RESULTS / "qa_llm.json").read_text())
    assert len(out) == len(pp) == 432
    rows = []
    for i, (prompt, sample) in enumerate(zip(pp, out, strict=True)):
        assert sample["row"] == i
        b = prompt["book"]
        ix = prompt["question"]
        q = labels(b)[ix - 1]
        answer = sample["answer"].strip()
        match, f1 = score(answer, q["reference"])
        ids = set(map(int, q["ids"].split(",")))
        hit = bool(ids.intersection(prompt["anchors"]))
        rows.append(
            dict(
                book=b,
                id=ix,
                reader=prompt["method"] + "_" + prompt["channel"],
                reference=q["reference"],
                generated=answer,
                hit=int(hit),
                unknown=int("unknown" in answer.lower()),
                exact=match,
                f1=f1,
            )
        )
    write("qa_detail", rows)
    summary = []
    for book in [*BOOKS, "both"]:
        for name in dict.fromkeys(r["reader"] for r in rows):
            s = [r for r in rows if r["reader"] == name and (book == "both" or book == r["book"])]
            summary.append(
                dict(
                    book=book,
                    model=name,
                    n=len(s),
                    exact=sum(r["exact"] for r in s),
                    unknown=sum(r["unknown"] for r in s),
                    f1=np.mean([r["f1"] for r in s]),
                    no_hit_match=sum(r["exact"] * (1 - r["hit"]) for r in s),
                )
            )
            if book == "both":
                print(summary[-1])
    write("qa", summary)


if __name__ == "__main__":
    main()
