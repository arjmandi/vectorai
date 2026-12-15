"""Independent whole-edition candidates and verified support coordinates."""

import json
import sys
import time
from pathlib import Path

from src.volumes import alignment, paragraphs

from .common import write
from .fetch import download, sha
from .hop_data import HOME, chapter, group, labels, titles

SERIES = json.loads(Path(__file__).with_name("volume_sources.json").read_bytes())
BASE = HOME / "volumes"
RAW = HOME / "texts"


def path(item):
    return RAW / item["file"]


def fetch():
    for run in SERIES:
        for item in run:
            p = path(item)
            if not p.exists():
                download(item["url"], p)
                time.sleep(2.1)
            assert sha(p) == item["sha256"] and p.stat().st_size == item["n"], p


def full(j):
    return json.loads((BASE / f"source-{j}.json").read_bytes())


def gold(j):
    return json.loads((BASE / f"evaluation-{j}.json").read_bytes())


def read(j, series=SERIES):
    docs, offsets = [], []
    assert series[j]
    for item in series[j]:
        p = path(item)
        assert sha(p) == item["sha256"]
        raw = p.read_bytes().decode("utf-8-sig")
        for a, b, word in paragraphs(raw):
            assert " ".join(raw[a:b].split()) == word
            docs.append(word)
            offsets.append((p.name, a, b))
    return docs, offsets


def build():
    BASE.mkdir(parents=True, exist_ok=True)
    stats = []
    for j in titles("all"):
        docs, offsets = read(j)
        source = chapter(j)
        x = dict(docs=docs, questions=source["questions"], offsets=offsets)
        (BASE / f"source-{j}.json").write_text(json.dumps(x, ensure_ascii=False))
        # References are introduced only after the standalone search space is written.
        q = labels(j)
        strict, mapping = alignment(docs, source["docs"])
        y = dict(**q, strict=strict, aligned=mapping)
        (BASE / f"evaluation-{j}.json").write_text(json.dumps(y))

        def count(g, q=q):
            return sum(all(g[k] for k in row) for row in q["target"])

        row = dict(
            book=j,
            split=group(j),
            paragraphs=len(docs),
            words=sum(len(p.split()) for p in docs),
            evidence=len(mapping),
            strict=sum(map(bool, strict)),
            matched=sum(map(bool, mapping)),
            multi=sum(len(idx) > 1 for idx in mapping),
            questions=len(q["target"]),
            exact=count(strict),
            aligned=count(mapping),
        )
        stats.append(row)
        print(j, len(docs), row["questions"], row["exact"], row["aligned"], flush=True)
    write("volume_inventory", stats)
    for name in ("train", "val", "test", "all"):
        print(name, {k: sum(stats[j][k] for j in titles(name)) for k in list(stats[0])[2:]})


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"fetch": fetch, "build": build}[job]()
