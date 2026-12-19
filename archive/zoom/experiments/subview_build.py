"""Training inputs in a private cache, computed from the same frozen comparison graph."""

import sys
import time

import numpy as np
import orjson
from rapidfuzz.distance import LCSseq

from src.overview import tokens
from src.subview import Pieces
from src.subview_offer import WIDTH, proposals
from src.window_flow import engine

from .common import write
from .edit_build import features, get, labels_file
from .edit_data import FIT
from .ladder_data import ROOT, VALID

AREA = ROOT / "subview"


def path(part, i):
    if part not in FIT:
        raise ValueError("Cache exists on fitting documents alone")
    return AREA / f"blocks-{part}-{i}.npz"


def targets(terms, views, offers, reference, verify=True):
    size = offers.size
    h = np.zeros(size.shape, "i2")
    d = np.zeros(offers.pairs.shape, "i2")
    score = []
    for i, shown in enumerate(views):
        x = [v for j in shown for v in terms[j]]
        if verify and any(
            sum(len(terms[k]) for k in shown[u : u + WIDTH]) != size[i, u // WIDTH]
            for u in range(0, len(shown), WIDTH)
        ):
            raise ArithmeticError("Inconsistent block sizes")
        parts = Pieces.from_terms(x, reference, size[i])
        if verify and LCSseq.similarity(x, reference) != parts.total:
            raise ArithmeticError("Inconsistent ordered match")
        h[i] = parts.h
        d[i] = parts.d
        score.append(2 * parts.total / max(1, len(x) + len(reference)))
    return dict(h=h, d=d, grade=np.array(score), target=np.full(len(h), len(reference), np.int32))


def encode(doc, row, offers, refs):
    codes = {}
    terms = [[codes.setdefault(t, len(codes)) for t in s] for s in doc.terms]
    return [
        targets(terms, row.views[j], offer, [codes.get(t, -1) for t in refs[j]])
        for j, offer in enumerate(offers)
    ]


def build(limit=False):
    AREA.mkdir(parents=True, exist_ok=True)
    stats = []
    engine()
    begin = time.perf_counter()
    for part in FIT:
        labels = orjson.loads((ROOT / f"train-{part}.json").read_bytes())
        with np.load(labels_file(part)) as y:
            previous = y["y"]
        index = 0
        for doc, obs in features(part):
            if labels[doc.i]["id"] != doc.identifier:
                raise ArithmeticError("Identity mismatch")
            row = get(part, doc.i, True)
            t = time.perf_counter()
            offers = [proposals(doc, obs, row, j) for j in range(3)]
            u = time.perf_counter()
            refs = [tokens(s) for s in labels[doc.i]["targets"]]
            credit = encode(doc, row, offers, refs)
            v = time.perf_counter()
            cols = {}
            for j, (x, y) in enumerate(zip(offers, credit, strict=True)):
                n = len(x.size)
                if not np.array_equal(y["grade"], previous[index : index + n]):
                    raise ArithmeticError("Lost an original training grade")
                index += n
                for k, r in (x.arrays() | y).items():
                    cols[f"{k}{j}"] = r
            f = path(part, doc.i)
            temp = f.with_suffix(".writing.npz")
            np.savez(temp, identifier=doc.identifier, **cols)
            temp.replace(f)
            stats.append(
                dict(
                    part=part,
                    index=doc.i,
                    id=doc.identifier,
                    vertices=sum(row.paths.size),
                    pieces=sum(x.count.sum() for x in offers),
                    self=sum(x["h"].sum() for x in credit),
                    links=sum(x["d"].sum() for x in credit),
                    earned=sum(x["h"].sum() - x["d"].sum() for x in credit),
                    bytes=f.stat().st_size,
                    inputs=u - t,
                    labels=v - u,
                    write=time.perf_counter() - v,
                )
            )
            if doc.i % 120 == 0 or doc.i + 1 == len(labels):
                print(
                    part,
                    doc.i,
                    len(labels),
                    len(stats),
                    round(time.perf_counter() - begin, 3),
                    flush=True,
                )
            if limit and len(stats) == 12:
                print(stats[0])
                return
        if index != len(previous):
            raise ArithmeticError("Missing cases")
    write("subview_build", stats)
    print(
        "verified",
        len(stats),
        sum(r["vertices"] for r in stats),
        sum(r["bytes"] for r in stats),
        flush=True,
    )


def packed(parts):
    if set(parts) & set(VALID) or any(p not in FIT for p in parts):
        raise ValueError("Use the earlier calibration papers")
    for p in parts:
        for i in range(len(orjson.loads((ROOT / f"train-{p}.json").read_bytes()))):
            with np.load(path(p, i)) as f:
                for j in range(3):
                    yield p, i, j, {k[:-1]: f[k] for k in f.files if k.endswith(str(j))}


if __name__ == "__main__":
    build("smoke" in sys.argv)
