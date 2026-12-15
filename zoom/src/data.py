"""Decouple the reader's context and requests from privileged evaluation data."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
RESULTS = ROOT / "results"
OUT = ROOT / "output"


def key(x):
    return hashlib.sha256(x.encode()).hexdigest()


@dataclass
class Panel:
    docs: list[str]
    queries: list[str]
    ids: list[str]
    cluster: np.ndarray
    labels: np.ndarray
    refs: list[list[str]]
    title: list[str]


def squad(split):
    if split in ("adv", "v2"):
        return challenge(split)
    src = "dev" if split == "test" else "train"
    articles = sorted(
        orjson.loads((CACHE / (src + ".json")).read_bytes())["data"], key=lambda x: key(x["title"])
    )
    i = {"fit": 0, "tune": 1, "check": 2, "test": 0, "spare": 3, "extra": 4, "stress": 5}[
        split
    ] * 48
    contexts, questions, ids, groups, labels, refs, titles = [], [], [], [], [], [], []
    for g, a in enumerate(articles[i : i + 48]):
        for p in a["paragraphs"]:
            for req in p["qas"]:
                ids.append(req["id"])
                questions.append(req["question"].strip())
                groups.append(g)
                labels.append(len(contexts))
                refs.append([a["text"] for a in req["answers"]])
            contexts.append(p["context"])
            titles.append(a["title"])
    assert len(set(ids)) == len(ids)
    return Panel(contexts, questions, ids, np.array(groups), np.array(labels), refs, titles)


def challenge(split):
    import pyarrow.parquet as pq

    docs = squad("test").docs.copy()
    titles = squad("test").title.copy()
    seen = {doc: i for i, doc in enumerate(docs)}
    data = pq.read_table(CACHE / (split + ".parquet")).to_pylist()
    gs = {t: i for i, t in enumerate(sorted(set(x["title"] for x in data)))}
    asks, ids, groups, labels, refs = [], [], [], [], []
    for x in data:
        if x["context"] not in seen:
            seen[x["context"]] = len(docs)
            docs.append(x["context"])
            titles.append(x["title"])
        asks.append(x["question"].strip())
        ids.append(x["id"])
        groups.append(gs[x["title"]])
        labels.append(seen[x["context"]])
        refs.append(x["answers"]["text"])
    return Panel(docs, asks, ids, np.array(groups), np.array(labels), refs, titles)
