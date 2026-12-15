"""Convert NovelHopQA to within-title retrieval. Only source and question files feed encoders."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.data import CACHE, key

from .common import write
from .fetch import download, sha

HOME = CACHE / "hop"
FILES = json.loads(Path(__file__).with_name("hop_sources.json").read_bytes())


def fetch():
    for name, item in FILES.items():
        p = download(item["url"], HOME / name)
        assert p.stat().st_size == item["n"] and sha(p) == item["sha256"]


def split_context(context, size):
    parts = context.split("\n\n")
    assert len(parts) == size
    if len(parts) > 1:
        for i, s in enumerate(parts):
            if not s.startswith(f"Paragraph {i + 1}:"):
                raise ValueError(f"Unmatched paragraph number {i + 1}")
    fragments = [" ".join(re.sub(r"^Paragraph \d+:\s*", "", s).split()) for s in parts]
    if not all(fragments):
        raise ValueError("Empty paragraph")
    return fragments


def compile_book(rows):
    # Reordering the rows changes neither the document IDs nor the request order.
    terms = {}
    evidence = {}
    for d in rows:
        docs = split_context(d["context"], d["number_of_hops"])
        q = d["question"]
        if q in evidence:
            raise ValueError("Duplicated question")
        evidence[q] = sorted(set(docs), key=key)
        terms[q] = [d["number_of_hops"], d.get("answer") is None]
    questions = sorted(evidence, key=key)
    documents = sorted({w for v in evidence.values() for w in v}, key=key)
    mapping = {w: i for i, w in enumerate(documents)}
    targets = [[mapping[s] for s in evidence[q]] for q in questions]
    return (
        dict(docs=documents, questions=questions),
        dict(
            target=targets,
            hops=[terms[q][0] for q in questions],
            missing=[terms[q][1] for q in questions],
        ),
    )


def chapter(j):
    return json.loads((HOME / f"source-{j}.json").read_bytes())


def labels(j):
    return json.loads((HOME / f"target-{j}.json").read_bytes())


def titles(split):
    if split == "train":
        return list(range(16))
    if split == "val":
        return list(range(16, 24))
    if split == "test":
        return list(range(24, 44))
    if split == "all":
        return list(range(44))
    raise ValueError(split)


def group(j):
    return "train" if j < 16 else "val" if j < 24 else "test"


def build():
    fetch()
    items = []
    for name in sorted(FILES):
        if name.endswith(".parquet"):
            items += pq.read_table(HOME / name).to_pylist()
    assert len({d["question"] for d in items}) == len(items) == 4345
    headings = sorted({d["book"] for d in items}, key=key)
    assert len(headings) == 44
    cross = {}
    out = []
    for j, title in enumerate(headings):
        rows = [r for r in items if r["book"] == title]
        src, ref = compile_book(rows)
        first = compile_book(rows[::-1])
        assert first == (src, ref)
        hits = 0
        for s in src["docs"]:
            if key(s) in cross and cross[key(s)] != group(j):
                hits += 1
            cross[key(s)] = group(j)
        n = [len(p.split()) for p in src["docs"]]
        sizes = [len(v) for v in ref["target"]]
        stats = dict(
            book=j,
            title=title,
            group=group(j),
            n=len(rows),
            passages=len(n),
            words=sum(n),
            p95_words=np.quantile(n, 0.95),
            largest=max(n),
            length=np.mean([len(q.split()) for q in src["questions"]]),
            asked=sum(ref["hops"]),
            needed=sum(sizes),
            missing=sum(ref["missing"]),
            overlap=hits,
            **{f"level{k}": ref["hops"].count(k) for k in range(1, 5)},
        )
        out.append(stats)
        (HOME / f"source-{j}.json").write_text(json.dumps(src, ensure_ascii=False))
        (HOME / f"target-{j}.json").write_text(json.dumps(ref))
    write("hop_inventory", out)
    for split in ("train", "val", "test", "all"):
        p = [out[j] for j in titles(split)]
        print(
            split,
            len(p),
            {
                k: sum(r[k] for r in p)
                for k in ("n", "passages", "words", "asked", "needed", "missing", "overlap")
            },
            min(r["passages"] for r in p),
        )


if __name__ == "__main__":
    for task in sys.argv[1:]:
        {"fetch": fetch, "build": build}[task]()
