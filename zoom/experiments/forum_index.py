"""Question and source preparation without reading judgments. Bound temporary memory by blocks."""

import sys
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
import orjson

from src.bekko import Bekko
from src.index import BM
from src.nano_order import check, fuse, ranking
from src.static_tables import similarity

from .common import write
from .dictionary_parity import load as table
from .forum_fetch import HOME, NAMES
from .nano_data import DOMAINS, records
from .nano_rank import STATIC, size
from .transfer_fetch import HOME as SAVED

DEV = tuple(NAMES[i] for i in (0, 5, 10))
TEST = tuple(name for name in NAMES if name not in DEV)
ORDER = (*DEV, *TEST)
VIEWS = ("full", "title")
CHUNK = 48


def old():
    return {
        entry["text"].strip().casefold() for name in DOMAINS for entry in records(name, "queries")
    }


@dataclass
class Material:
    task: str
    qid: dict
    did: dict
    questions: list
    title: list
    full: list


def load(name):
    qid, did = {}, {}
    ask, titles, docs = [], [], []
    with (HOME / name / "queries.jsonl").open("rb") as f:
        for line in f:
            p = orjson.loads(line)
            qid[p["_id"]] = len(ask)
            ask.append(p["text"])
    with (HOME / name / "corpus.jsonl").open("rb") as f:
        for line in f:
            p = orjson.loads(line)
            did[p["_id"]] = len(docs)
            titles.append(p["title"].strip())
            docs.append((p["title"] + " " + p["text"]).strip())
    assert len(ask) == len(qid) and len(docs) == len(did) and not qid.keys() & did.keys()
    return Material(name, qid, did, ask, titles, docs)


def blocks(n):
    for j in range(0, n, CHUNK):
        yield slice(j, min(j + CHUNK, n))


def path(name, view, key="initial"):
    return HOME / name / (key + "-" + view + ".npz")


def table_inputs():
    tables = {}
    for k in STATIC:
        if k != "lexical":
            a = clock()
            t = Bekko(SAVED / "bekko") if k == "bekko" else table(k)
            tables[k] = (t, clock() - a)
    return tables


def getrank(questions, docs, key, models):
    n = len(questions)
    s = clock()
    if key == "lexical":
        v = BM(docs)
        b = clock()
        ids = np.vstack([ranking(v.score(questions[sl]), 512) for sl in blocks(n)])
        return ids, (0, b - s, 0, clock() - b, size(v.matrix))
    t, opening = models[key]
    d = t.encode(docs)
    b = clock()
    q = t.encode(questions) if key == "bekko" else t.encode(questions, True)
    h = clock()
    ids = np.vstack([ranking(similarity(q[sl], d), 512) for sl in blocks(n)])
    return ids, (opening, b - s, h - b, clock() - h, size(d))


def combine(ids, ndoc):
    return np.vstack([fuse([part[sl] for part in ids], ndoc) for sl in blocks(len(ids[0]))])


def book(b, view, tables):
    dest = path(b.task, view)
    docs = getattr(b, view)
    if not dest.exists():
        costs = []
        positions = {}
        for k in STATIC:
            ids, log = getrank(b.questions, docs, k, tables)
            positions[k] = check(ids, len(docs))
            costs.append(log)
            print(b.task, view, k, round(sum(log[1:4]), 2), flush=True)
        a = clock()
        positions["static"] = combine(list(positions.values()), len(docs))
        costs.append((0, 0, 0, clock() - a, 0))
        temp = dest.with_suffix(".temporary.npz")
        np.savez(temp, **positions, cost=costs)
        temp.replace(dest)
    with np.load(dest) as f:
        assert all(f[k].shape == (len(b.questions), 512) for k in (*STATIC, "static"))
        return f["cost"]


def rows_for(name, view, keys, marks):
    for k, (opening, build, encode, rank, mem) in zip(keys, marks, strict=True):
        yield dict(
            task=name,
            view=view,
            method=k,
            load=opening,
            build=build,
            query=encode,
            rank=rank,
            search=encode + rank,
            bytes=int(mem),
        )


def run():
    tables = table_inputs()
    seen = old()
    log = []
    rows = []
    for name in ORDER:
        b = load(name)
        rows.append(
            dict(
                task=name,
                part="dev" if name in DEV else "test",
                n=len(b.questions),
                docs=len(b.title),
                duplicate=len(b.questions) - len(set(b.questions)),
                empty_title=b.title.count(""),
                empty_full=b.full.count(""),
                empty_query=sum(not q.strip() for q in b.questions),
                previous=sum(q.strip().casefold() in seen for q in b.questions),
            )
        )
        write("forum_data", rows)
        for view in VIEWS:
            log.extend(rows_for(name, view, (*STATIC, "fusion"), book(b, view, tables)))
            write("forum_index", log)


def contextual():
    import torch

    from .literary_bert import PREFIX, Encoder

    torch.set_num_threads(2)
    s = clock()
    t = Encoder()
    cold = clock() - s
    log = []
    for view in VIEWS[::-1]:
        for name in ORDER:
            p = path(name, view, "dense")
            if not p.exists():
                b = load(name)
                a = clock()
                texts = getattr(b, view)
                parts = [t.embed(texts[i : i + 2048], 512, 16) for i in range(0, len(texts), 2048)]
                d, ld = [np.concatenate(v) for v in zip(*parts, strict=True)]
                del parts
                h = clock()
                details = []
                ids = {}
                for key, questions in (
                    ("plain", b.questions),
                    ("bge", [PREFIX + q for q in b.questions]),
                ):
                    s = clock()
                    q, length = t.embed(questions, 512, 16)
                    r = clock()
                    ids[key] = np.vstack(
                        [ranking(similarity(q[sl], d), 512) for sl in blocks(len(q))]
                    )
                    details.append(
                        [cold, h - a, r - s, clock() - r, size(d), ld.sum(), length.sum()]
                    )
                u = p.with_suffix(".temporary.npz")
                np.savez(u, **ids, cost=details)
                u.replace(p)
                print(name, view, round(h - a, 2), flush=True)
                del d, b
            with np.load(p) as f:
                for k, v in zip(("plain", "bge"), f["cost"], strict=True):
                    row = next(rows_for(name, view, [k], [v[:5]]))
                    log.append(dict(**row, documents_tokens=int(v[5]), query_tokens=int(v[6])))
            write("forum_dense", log)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"static": run, "bge": contextual}[job]()
