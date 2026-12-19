"""Audit disjoint book and chapter ranges in the pinned BookSum distribution."""

import hashlib
import json
import re
import sys
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict

from src.story_text import Edition, intervals

from .common import write
from .fetch import CACHE, download, sha

HOME = CACHE / "shelf"
BASE = "https://huggingface.co/datasets/ubaada/booksum-complete-cleaned/resolve/ac3b2a4b161716d5611fcc98a50051f451d91ef7/"
CHECK = {
    "books_test": "9d9208d6c624e2c5b5fb8d19beef22466523edc398e0a72d9d7db6bd0d5b3d56",
    "books_train": "17019537454a7223b6e64acd610b63e115fcd01eae4c4bde6863e8411ffb45ae",
    "books_val": "7469d4f3ad7e33268ca5fd1873cc412d8ebfd23dac9ee96a23aafb3de9152ea7",
    "chapters_test": "05e604825b6f95a892e84e2b7fd8662ac065a27a6bcb54248e408e63d382c4e7",
    "chapters_train": "886e3bf07c92746466c8ea1f5fd68c47c6603b92bb22b76a732cc503c470d1ff",
    "chapters_val": "81523c3aa6dda65e6968818c4309a66afacfb74008fceac344d93c1b6811e689",
}
SPLITS = ("test", "val", "train")


def fetch():
    for k, target in CHECK.items():
        path = download(BASE + k.replace("_", "/") + ".jsonl", HOME / (k + ".jsonl"))
        if sha(path) != target:
            raise ValueError("BookSum release has changed")


def raw(k, split):
    with open(HOME / f"{k}_{split}.jsonl") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def unique(r):
    return sorted({" ".join((z["text"] or "").split()) for z in r["summary"]} - {""})


def identify(r):
    t = r.get("title", r.get("book_title"))
    v = re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", t).lower())
    return {
        f"id:{r['bid']}",
        "title:" + v,
        "bytes:" + hashlib.sha256(" ".join(r["text"].split()).encode()).hexdigest(),
    }


def disjoint(ranges):
    """Largest disjoint count, then most words, then first in endpoint order."""
    choices = sorted(set(ranges), key=lambda p: (p[1], p[0]))
    ends = [b for a, b in choices]
    best = [(0, 0)]
    trace = [[]]
    for j, (a, b) in enumerate(choices):
        k = bisect_right(ends, a, 0, j)
        new = (best[k][0] + 1, best[k][1] + b - a)
        if new > best[-1]:
            best.append(new)
            trace.append(trace[k] + [(a, b)])
        else:
            best.append(best[-1])
            trace.append(trace[-1])
    return trace[-1]


def prepare():
    prior = set()
    counts = []
    audit = []
    for split in SPLITS:
        present = set()
        held = Counter()
        group = defaultdict(list)
        for r in raw("chapters", split):
            keys = identify(r)
            present |= keys
            if r["is_aggregate"]:
                held["aggregate"] += 1
            elif keys & prior:
                held["conflicting"] += 1
            elif not unique(r):
                held["empty"] += 1
            else:
                group[r["bid"]].append((r["text"], unique(r)))
        vol = set()
        kept = []
        skips = []
        for r in raw("books", split):
            keys = identify(r)
            present |= keys
            if keys & (prior | vol):
                skips.append(str(r["bid"]))
                continue
            vol |= keys
            t = r["text"]
            bid = r["bid"]
            tasks = group.pop(bid, [])
            pos = intervals(t, [x for x, _ in tasks])
            candidates = defaultdict(set)
            for (_, refs), address in zip(tasks, pos, strict=True):
                if address is None:
                    held["missing"] += 1
                elif address is False:
                    held["ambiguous"] += 1
                else:
                    if address in candidates:
                        held["merged"] += 1
                    candidates[address].update(refs)
            keep = disjoint(candidates)
            held["overlap"] += len(candidates) - len(keep)
            ed = Edition.parse(t, keep)
            assert ed.excerpts(list(range(len(ed))))[0]["text"] == t
            tags = [sorted(candidates[k]) for k in keep]
            body = dict(text=t, title=r["title"], bid=bid, chapters=keep)
            labels = dict(book=unique(r), chapters=tags)
            assert labels["book"] and len(tags) == sum(assigned for _, _, assigned in ed.ranges)
            path = HOME / f"{split}-{bid}"
            path.with_suffix(".source").write_text(json.dumps(body, ensure_ascii=False))
            path.with_suffix(".reference").write_text(json.dumps(labels, ensure_ascii=False))
            kept.append(bid)
            audit.append(
                dict(
                    split=split,
                    book=bid,
                    words=len(ed.spans),
                    sentences=len(ed),
                    sections=len(ed.ranges),
                    aligned=len(tags),
                    chapter_words=sum(b - a for a, b in keep),
                    book_refs=len(labels["book"]),
                    chapter_refs=sum(map(len, tags)),
                )
            )
        held["absent"] = sum(map(len, group.values()))
        (HOME / f"ids_{split}.json").write_text(json.dumps(kept))
        info = dict(
            split=split,
            books=len(kept),
            skipped=len(skips),
            with_chapters=sum(z["aligned"] > 0 for z in audit if z["split"] == split),
            chapters=sum(z["aligned"] for z in audit if z["split"] == split),
            **{
                k: held[k]
                for k in (
                    "aggregate",
                    "conflicting",
                    "empty",
                    "absent",
                    "missing",
                    "ambiguous",
                    "merged",
                    "overlap",
                )
            },
        )
        print(info, "skipped", skips, flush=True)
        counts.append(info)
        prior |= present
    write("story_books", audit)
    write("story_split", counts)


def ids(split):
    return json.loads((HOME / f"ids_{split}.json").read_bytes())


def load(split, bid):
    src = json.loads((HOME / f"{split}-{bid}.source").read_bytes())
    return Edition.parse(src["text"], src["chapters"])


def targets(split, bid):
    return json.loads((HOME / f"{split}-{bid}.reference").read_bytes())


if __name__ == "__main__":
    for task in sys.argv[1:]:
        {"fetch": fetch, "prepare": prepare}[task]()
