"""Source components for the complete short MuSiQue-Ans contexts. No question scoring."""

import json
from collections import Counter

import numpy as np
from hop_inventory import SHA, document, hashed, normalize, rows
from relation_news import SPEC as NEWS
from relation_news import words
from surface_fit import ROOT, checked, encode, parts
from surface_fit import rows as data_rows

from common import save_json

LIMIT = 1536
DEV = 6
SPLIT = ROOT / "hop-split.json"


def atoms(row, ids):
    for x in row["question_decomposition"]:
        yield ("step", x["id"])
    for x in row["paragraphs"]:
        yield ("passage", hashed(normalize(x["paragraph_text"])))
    yield from (("pieces", key) for key in parts(ids))
    yield from (("words", key) for key in words(document(row)))


def training(tok):
    """Reconstruct exactly the NewsQA observations from the preexisting receipt."""
    import hashlib

    audit = json.loads(NEWS.read_text())
    if not audit["original_prefix"]:
        raise ValueError("Check prior training separately")
    accepted = audit["accepted"]
    wanted = {x["sha256"]: x["positions"] for x in accepted}
    found = {}
    used = set()
    for doc in data_rows("NewsQA"):
        s = doc["context"]
        uid = hashed(s)
        if uid not in wanted:
            continue
        found[uid] = encode(tok, s)[: wanted[uid]]
        used.update(("words", v) for v in words(s))
        used.add(("passage", hashed(normalize(s))))
        if len(found) == len(wanted):
            break
    ids = np.concatenate([found[item["sha256"]] for item in accepted])
    if hashlib.sha256(ids.tobytes()).hexdigest() != audit["digest"]:
        raise ValueError("Wrong training corpus")
    used.update(("pieces", v) for v in parts(ids))
    return used


class Groups:
    def __init__(self):
        self.parents = {}
        self.first = {}
        self.hits = Counter()

    def root(self, i):
        parent = self.parents.setdefault(i, i)
        if parent != i:
            self.parents[i] = self.root(parent)
        return self.parents[i]

    def include(self, i, tokens):
        self.root(i)
        seen = set()
        for token in tokens:
            old = self.first.setdefault(token, i)
            if old != i:
                seen.add(token[0])
                x, y = self.root(old), self.root(i)
                self.parents[max(x, y)] = min(x, y)
        self.hits.update(seen)


def eligible(tok):
    keep = []
    first = None
    for i, r in enumerate(rows()):
        txt = document(r)
        ids = encode(tok, txt)
        if i == 0:
            first = (r, ids)
        if len(ids) <= LIMIT:
            keep.append((i, r, ids))
    if len(keep) != 88:
        raise ValueError("Short context inventory changed")
    return first, keep


def generate(tok):
    first, items = eligible(tok)
    news = training(tok)
    graph = Groups()
    graph.include(-1, atoms(*first))
    overlap = {}
    for i, r, ids in items:
        keys = list(atoms(r, ids))
        graph.include(i, keys)
        kinds = sorted({k[0] for k in keys if k in news})
        if kinds:
            overlap[i] = kinds
    seen = {graph.root(-1)} | {graph.root(i) for i in overlap}
    seen.update(graph.root(i) for i, _, _ in items[:DEV])
    spec = dict(
        data=SHA,
        limit=LIMIT,
        first=DEV,
        training=[dict(i=i, keys=k) for i, k in overlap.items()],
        overlaps=dict(graph.hits),
        dev=[],
        held=[],
    )
    for i, r, ids in items:
        text = document(r)
        root = graph.root(i)
        split = "dev" if root in seen else "held"
        spec[split].append(
            dict(
                i=i,
                group=root,
                sha256=hashed(text),
                n=len(ids),
                bytes=len(text.encode()),
                steps=len(r["question_decomposition"]),
                paragraphs=len(r["paragraphs"]),
            )
        )
    return spec


def take(tok, spec, split):
    want = {r["i"]: r for r in spec[split]}
    for i, r in enumerate(rows()):
        if i in want:
            x = want.pop(i)
            txt = document(r)
            if hashed(txt) != x["sha256"]:
                raise ValueError("Changed source")
            ids = encode(tok, txt)
            if len(ids) != x["n"]:
                raise ValueError("Length mismatch")
            yield x, r, ids
            if not want:
                return
    if want:
        raise ValueError("Missing sources")


def main():
    spec = generate(checked())
    if SPLIT.exists():
        if spec != json.loads(SPLIT.read_text()):
            raise ValueError("Changed cohort")
    else:
        save_json(SPLIT, spec)
    print("news", len(spec["training"]), spec["overlaps"], flush=True)
    for k in ("dev", "held"):
        rows = spec[k]
        print(
            k,
            len(rows),
            len({x["group"] for x in rows}),
            sum(x["n"] for x in rows),
            sum(x["bytes"] for x in rows),
            dict(Counter(x["steps"] for x in rows)),
            flush=True,
        )


if __name__ == "__main__":
    main()
