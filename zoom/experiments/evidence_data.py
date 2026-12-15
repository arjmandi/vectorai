"""Reconstruct source-only passage lists before attaching any QASPER labels."""

import csv
import tarfile
from dataclasses import dataclass

import orjson

from src.data import CACHE, ROOT, key


@dataclass
class Source:
    id: str
    docs: list[str]
    sections: list[str]
    requests: list[str]
    ids: list[str]
    gold: list[set[int]]
    flags: list[str]


def papers(split):
    if split == "novels":
        book = ROOT.parent / "bookfield"
        with (book / "data/questions.tsv").open() as f:
            queries = list(csv.DictReader(f, delimiter="\t"))
        out = []
        for title in ["alice", "oz"]:
            doc = orjson.loads((book / f"tmp/{title}-passages.json").read_bytes())
            text = [d["text"] for d in doc]
            qs = [x for x in queries if x["book"] == title]
            out.append(
                Source(
                    title,
                    text,
                    [str(x["ch"]) for x in doc],
                    [x["question"] for x in qs],
                    [str(i) for i in range(len(qs))],
                    [set(map(int, x["ids"].split(","))) for x in qs],
                    ["resolved"] * len(qs),
                )
            )
        return out
    filename = "qasper-test-and-evaluator.tgz" if split == "test" else "qasper-train-dev.tgz"
    with tarfile.open(CACHE / filename) as t:
        values = orjson.loads(t.extractfile(f"qasper-{split}-v0.3.json").read())
    out = []
    for pid in sorted(values, key=key):
        paper = values[pid]
        body = [("Abstract", paper["abstract"])]
        for s in paper["full_text"]:
            body.extend((s["section_name"] or "", p) for p in s["paragraphs"])
        docs = []
        sections = []
        seen = {}
        for sec, passage in body:
            if not passage or not passage.strip() or passage in seen:
                continue
            seen[passage] = len(docs)
            docs.append(passage)
            sections.append(sec)
        qs, ids, gold, flags = [], [], [], []
        for q in paper["qas"]:
            qs.append(q["question"])
            ids.append(q["question_id"])
            ans = [a["answer"] for a in q["answers"] if not a["answer"]["unanswerable"]]
            marks = {x for a in ans for x in a["evidence"] if x}
            ids_found = {seen[t] for t in marks if t in seen}
            gold.append(ids_found)
            if not ans:
                flags.append("unanswerable")
            elif not marks:
                flags.append("empty")
            elif ids_found:
                flags.append("resolved" if len(ids_found) == len(marks) else "partial")
            elif all(t.startswith("FLOAT SELECTED:") for t in marks):
                flags.append("figure_or_table")
            else:
                flags.append("unlocated")
        assert len(docs) and len(qs)
        out.append(Source(pid, docs, sections, qs, ids, gold, flags))
    return out


def inventory():
    from collections import Counter

    from .common import write

    rows = []
    for split in ["train", "dev", "test", "novels"]:
        data = papers(split)
        cnt = Counter(s for p in data for s in p.flags)
        n = sum(len(p.requests) for p in data)
        e = sum(len(x) > 0 for p in data for x in p.gold)
        multi = sum(len(x) > 1 for p in data for x in p.gold)
        out = dict(
            split=split,
            collections=len(data),
            paragraphs=sum(len(p.docs) for p in data),
            questions=n,
            eligible=e,
            multi=multi,
            **{
                v: cnt[v]
                for v in [
                    "resolved",
                    "partial",
                    "unanswerable",
                    "empty",
                    "unlocated",
                    "figure_or_table",
                ]
            },
        )
        rows.append(out)
        assert e == cnt["resolved"] + cnt["partial"]
        print(out, min(len(p.docs) for p in data))
    write("evidence_inventory", rows)


if __name__ == "__main__":
    inventory()
