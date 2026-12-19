"""Grader-only exact left anchors, two queries unchanged through all four versions."""

from qa_data import Source
from scope_bind import answers, prompt
from scope_sources import VERSIONS, prepare, text_key
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import save_json


def questions(tok, raw, info, v):
    body = decoded(tok, raw)
    if text_key(body) != info["uids"][v]:
        raise ValueError("Wrong question source")
    rows = []
    for j, key in enumerate(("not", info["positive"])):
        site = j ^ (VERSIONS.index(v) >> 1)
        a, b = info["spans"]["subject"][site]
        q = prompt(info["auxiliary"], key)
        word = decoded(tok, raw[a:b]).strip()
        rows.append(
            dict(
                question=q,
                qid=text_key(q),
                spans=[(a, b)],
                answers=[word],
                site=site,
                support=info["supports"][site],
            )
        )
    return Source(body, raw, rows, info["uids"][v], info["group"])


def raw_check(tok, docs, spec):
    rows = []
    for i, rec in enumerate(docs):
        pattern = None
        seen = [set(), set()]
        for v in VERSIONS:
            raw = rec[v]
            doc = questions(tok, raw, spec[i], v)
            qs = [a["question"] for a in doc.question_rows]
            if pattern is not None and qs != pattern:
                raise ValueError("Prompt changed")
            pattern = qs
            out = answers(tok, raw, qs)
            for k, (a, pair) in enumerate(zip(doc.question_rows, out, strict=True)):
                if tuple(pair) != a["spans"][0]:
                    raise ValueError("Source words are not recoverable")
                seen[k].add((a["answers"][0], a["spans"][0]))
        if any(len(x) != 4 for x in seen):
            raise ValueError("Expected four distinct answer and location pairs")
        rows.append(
            dict(
                i=i,
                group=spec[i]["group"],
                prompts=[text_key(x) for x in pattern],
                combinations=[len(x) for x in seen],
            )
        )
    return rows


def main():
    tok = checked()
    docs, meta = prepare(tok)
    result = {k: raw_check(tok, v, meta[k]) for k, v in docs.items()}
    save_json(ROOT / "scope-questions.json", result)
    print({k: len(v) * 8 for k, v in result.items()})


if __name__ == "__main__":
    main()
