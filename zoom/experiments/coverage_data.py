"""One raw peak extraction per query for the interval-mass forecasts."""

import re
import sys
import time

import numpy as np
import pandas as pd

from src.data import CACHE, RESULTS, key
from src.wordfield import Library, engine, prepare

from .common import write
from .extend import panel
from .relic_data import books, gold, questions


def corpus(split):
    if split == "trial":
        source, q, header, start, size, edge = panel()
        return (
            source,
            q,
            np.array([a["book"] for a in header]),
            np.array([a["digest"] for a in header]),
            start,
            size,
            edge,
        )
    seen = pd.read_csv(RESULTS / "relic_inventory.csv")
    ids = seen[seen.tag == "train"]
    if split == "cal":
        ids = seen[seen.tag == "extra"].iloc[10000:14096]
    elif split == "hold":
        ids = seen[seen.tag == "extra"].iloc[14096:]
    elif split != "fit":
        raise ValueError(split)
    source = books()
    allnames = sorted(seen[seen.tag == "train"].book.unique(), key=key)
    assert len(allnames) == 51 and all(t in allnames for t in ids.book)
    source = {t: source[t] for t in allnames}
    texts = questions()
    labels = gold()
    edges = np.r_[0, np.cumsum([len(x) for x in source.values()])]
    q = [(texts[i]["before"], texts[i]["after"]) for i in ids.row]
    start = np.array(
        [
            edges[allnames.index(t)] + labels[i]["start"]
            for t, i in zip(ids.book, ids.row, strict=True)
        ]
    )
    return (
        source,
        q,
        ids.book.to_numpy(str),
        ids.digest.to_numpy(str),
        start,
        ids.length.to_numpy(),
        edges,
    )


def attributes(source):
    names = re.compile(r"\b[A-Z][a-z]+")
    row = []
    for book in source.values():
        for s in book:
            a = s.strip()
            row.append(
                [
                    len(s.split()),
                    len(names.findall(s)),
                    int(bool(a) and a[0] in "“‘\"'"),
                    int(bool(a) and a[-1] in "”’\"'"),
                    int(bool("?" in a or "!" in a)),
                    a.count(","),
                ]
            )
    return np.array(row, "f")


def contexts(q):
    data = []
    for pair in q:
        side = []
        for s in pair:
            side.extend(
                [
                    len(s.split()),
                    s.count("“") + s.count('"'),
                    s.count("("),
                    s.count(":"),
                    sum(t.istitle() for t in s.split()),
                ]
            )
        data.append(side)
    return np.array(data, "f")


def make(splits):
    table = engine()
    packs = {}
    for split in splits:
        source, q, group, digests, start, size, edges = corpus(split)
        packs[split] = dict(
            query=q,
            group=group,
            digests=digests,
            target=start,
            length=size,
            centers=np.zeros((len(q), 64), "i"),
            field=np.zeros((len(q), 64, 36), "f"),
            work=np.zeros((len(q), 4), "i"),
        )
    assert len({len(v["group"]) for v in packs.values()}) == len(splits)
    meta = attributes(source)
    phases = []
    for part in range(0, len(source), 17):
        docs = {k: source[k] for k in list(source)[part : part + 17]}
        assert len(docs) == 17
        start = time.perf_counter()
        library = Library(docs, table)
        setup = time.perf_counter() - start
        for split, rec in packs.items():
            idx = np.flatnonzero(np.isin(rec["group"], list(docs)))
            prompts = [rec["query"][i] for i in idx]
            start = time.perf_counter()
            inputs = [prepare(*v) for v in prompts]
            loc, v, stats = library.table.describe(inputs)
            took = time.perf_counter() - start
            rec["centers"][idx] = loc + edges[part]
            rec["field"][idx] = v
            rec["work"][idx] = stats
            phases.append(
                dict(
                    split=split,
                    part=part,
                    questions=len(idx),
                    books=len(docs),
                    terms=library.table.terms,
                    built=setup,
                    queries=took,
                    sites=stats[:, 1].mean(),
                )
            )
            print(split, part, len(idx), round(setup, 2), round(took, 2), flush=True)
        del library
    for split, v in packs.items():
        assert (v["centers"] >= 2).all() and (v["length"] >= 1).all()
        current = v.pop("query")
        if split == "trial":
            z = np.load(CACHE / "more.npz")
            assert np.array_equal(v["centers"], z["loc"]) and np.array_equal(
                v["target"], z["target"]
            )
            assert np.allclose(v["field"][:, :, 0], z["v"], rtol=1.0e-6)
        np.savez(
            CACHE / f"latent_{split}.npz", **v, meta=meta, edges=edges, query=contexts(current)
        )
        write(f"latent_{split}_setup", [d for d in phases if d["split"] == split])


if __name__ == "__main__":
    if "training" in sys.argv:
        make(["fit", "cal", "hold"])
    if "trial" in sys.argv:
        make(["trial"])
