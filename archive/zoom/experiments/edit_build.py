"""Build source-only graphs. Attach rewards only to separate calibration and selector files."""

import argparse
import time
from dataclasses import dataclass

import numpy as np
import orjson
from rapidfuzz.distance import LCSseq

from src.edit_features import OBSERVED, Reading, Source, measure
from src.edit_graph import Paths
from src.overview import BUDGETS, tokens
from src.quotations import NEGATION, build

from .common import write
from .edit_data import FIT
from .ladder_data import NEW, ROOT, VALID
from .ladder_views import forecasts, sheets
from .scidata import load

AREA = ROOT / "edits"
SPLITS = {"fit": FIT, "dev": VALID, "audit": NEW}


def labels_file(p):
    if p not in FIT + VALID:
        raise ValueError("This stage has no access to test references")
    return AREA / f"response-{p}.npz"


def file(part, i):
    return AREA / f"graph-{part}-{i}.npz"


@dataclass
class Record:
    part: str
    i: int
    identifier: str
    baseline: dict
    paths: Paths
    states: list
    views: list | None = None

    def unpack(self, p):
        if self.views is None:
            raise ValueError("Request the source addresses first")
        return tuple(v[k] for v, k in zip(self.views, p, strict=True))


def store(doc, g, readings):
    values = dict(
        id=np.array(doc.identifier),
        baseline=np.frombuffer(orjson.dumps(g.baseline), dtype="u1"),
        left=g.paths.left,
        right=g.paths.right,
        width=len(doc.group.valid),
    )
    for j, z in enumerate(readings):
        for k in ("anchors", "x", "overlap", "common"):
            values[f"{k}{j}"] = getattr(z, k)
        values[f"mask{j}"] = np.packbits(g.masks[j], axis=1)
    target = file(doc.part, doc.i)
    temp = target.with_suffix(".temporary.npz")
    np.savez(temp, **values)
    temp.replace(target)
    return target.stat().st_size


def get(part, index, addresses=False):
    with np.load(file(part, index)) as d:
        meta = orjson.loads(d["baseline"].tobytes())
        paths = Paths(d["left"], d["right"])
        identifier = str(d["id"].item())
        readings = []
        views = [] if addresses else None
        for j in range(3):
            readings.append(Reading(*(d[f"{k}{j}"] for k in ("anchors", "x", "overlap", "common"))))
            if addresses:
                v = np.unpackbits(d[f"mask{j}"], axis=1, count=int(d["width"]))
                views.append([tuple(np.flatnonzero(x).tolist()) for x in v])
    return Record(part, index, identifier, meta, paths, readings, views)


def available(parts, addresses=False):
    for p in parts:
        for i, row in enumerate(load(p)):
            r = get(p, i, addresses)
            if r.identifier != row["id"]:
                raise ValueError("Different source order")
            yield r


def checked(doc, g):
    maximum = (1, 10, 16)
    for j, layer in enumerate(g.vertices):
        for x in layer:
            if len(x) > BUDGETS[j] or g.guarded.scope.omitted(x):
                raise ArithmeticError("Invalid visible set")
            quotes = g.guarded.quote(x)
            if len(quotes) > maximum[j]:
                raise ArithmeticError("Unexpected fragmentation")
            for q in quotes:
                if q.stop - q.start < 5:
                    raise ArithmeticError("Quote too short")
                if q.start > 0 or q.stop != len(doc.words[q.sentence]):
                    if NEGATION.search(doc.sentences[q.sentence]):
                        raise ArithmeticError("Fragmented a protected sentence")
    for mode, (a, b, c) in g.baseline.items():
        if not mode.endswith("free") and not (g.paths.left[a, b] and g.paths.right[b, c]):
            raise ArithmeticError("Incompatible reference-free baseline")


def features(p):
    heads = {k: forecasts(p, k) for k in OBSERVED}
    for doc in sheets(p):
        i = doc.i
        if i % 12 == 0:
            with np.load(ROOT / f"source-{p}-{i}.npz") as r:
                w, s, word, sentence, concept = (
                    r[k] for k in ("ptr", "sent", "word", "sentence", "concept")
                )
        j = i % 12
        u = slice(w[j], w[j + 1])
        v = slice(s[j], s[j + 1])
        obs = Source(word[u], sentence[v], concept[u], {k: a[i] for k, a in heads.items()})
        yield doc, obs


def response(p):
    out = []
    items = orjson.loads((ROOT / f"train-{p}.json").read_bytes()) if p in FIT else load(p)
    for i, rec in enumerate(sheets(p)):
        row = items[i]
        g = get(p, i, True)
        if g.identifier != rec.identifier or g.identifier != row["id"]:
            raise ValueError("Different source order")
        for j, views in enumerate(g.views):
            y = tokens(row["targets"][j])
            for v in views:
                x = rec.ids(v)
                out.append(2 * LCSseq.similarity(x, y) / max(1, len(x) + len(y)))
    np.savez(labels_file(p), y=np.array(out))


def labeled(parts):
    for p in parts:
        with np.load(labels_file(p)) as f:
            y = f["y"]
        start = 0
        for row in available([p]):
            targets = []
            for n in row.paths.size:
                targets.append(y[start : start + n])
                start += n
            yield row, targets
        assert start == len(y)


def run(phase):
    AREA.mkdir(exist_ok=True, parents=True)
    stats = []
    begin = time.perf_counter()
    for part in SPLITS[phase]:
        for doc, obs in features(part):
            a = time.perf_counter()
            g = build(doc.words, obs.predictions, obs.sentence[:, 7:10].astype("f"))
            b = time.perf_counter()
            z = [measure(g, obs, j) for j in range(3)]
            c = time.perf_counter()
            checked(doc, g)
            n = store(doc, g, z)
            if doc.i == 0:
                record = get(part, doc.i, True)
                assert record.views == g.vertices
                assert record.paths.count == g.paths.count
                for j, u in enumerate(record.states):
                    np.testing.assert_array_equal(u.x, z[j].x)
                    np.testing.assert_array_equal(u.inputs(), z[j].inputs())
            stats.append(
                dict(
                    part=part,
                    index=doc.i,
                    id=doc.identifier,
                    words=len(obs.word),
                    protected=sum(bool(NEGATION.search(q)) for q in doc.sentences),
                    candidates=sum(g.paths.size),
                    short=g.paths.size[0],
                    medium=g.paths.size[1],
                    long=g.paths.size[2],
                    paths=g.paths.count,
                    free=np.prod(g.paths.size),
                    edges=sum(len(k.overlap) for k in z),
                    dense=sum(v * (v - 1) // 2 for v in g.paths.size),
                    setup=b - a,
                    features=c - b,
                    bytes=n,
                )
            )
            if doc.i % 48 == 0:
                print(
                    part,
                    doc.i,
                    g.paths.size,
                    g.paths.count,
                    round(time.perf_counter() - begin, 1),
                    flush=True,
                )
                write("edit_build_" + phase, stats)
        if part in FIT + VALID:
            response(part)
    write("edit_build_" + phase, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=list(SPLITS))
    run(p.parse_args().phase)
