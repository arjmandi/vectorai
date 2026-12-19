"""Audit of the frozen, four-sentence outputs. Only the cited excerpt(s) count as support."""

import hashlib
import json
import re

from .common import DATA, RESULTS, dump, write


def main():
    raw = (RESULTS / "narrative_llm.json").read_bytes()
    checks = json.loads((DATA / "narrative_review.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == checks["sha256"], (
        "New summaries need a new assessment"
    )
    prompts = json.loads((DATA / "narrative_prompts.json").read_text())
    rows = []
    preview = {}
    for i, (prompt, sample, notes) in enumerate(
        zip(prompts, json.loads(raw), checks["judgments"], strict=True)
    ):
        b = prompt["book"]
        n = prompt["intervals"]
        assert i == sample["row"]
        excerpts = {int(k): v for k, v in re.findall(r"(?m)^\[(\d+)\] (.*)$", prompt["prompt"])}
        assert set(excerpts) == set(prompt["ids"])
        lines = [a.strip() for a in sample["answer"].splitlines() if a.strip()]
        assert len(lines) == len(notes) == 4
        detail = []
        for j, (sentence, check) in enumerate(zip(lines, notes, strict=True)):
            ids = [int(k) for k in re.findall(r"\[(\d+)\]", sentence)]
            assert set(ids) <= set(excerpts)
            detail.append(dict(sentence=sentence, ids=ids, verdict=check[0], explanation=check[1]))
            rows.append(
                dict(
                    book=b,
                    intervals=n,
                    line=j + 1,
                    generated=sentence,
                    cited=" ".join(map(str, ids)),
                    verdict=check[0],
                    explanation=check[1],
                    evidence=" ".join(f"[{k}] {excerpts[k]}" for k in ids),
                )
            )
        preview.setdefault(b, {})[n] = detail
    dump("narrative", preview)
    write("narrative", rows)
    for result in ("supported", "extra", "conflict"):
        print(result, len([x for x in rows if x["verdict"] == result]))


if __name__ == "__main__":
    main()
