"""Proposals, one-question token statistics and label-free scoring inputs."""

import csv
import time

import numpy as np

from src.data import RESULTS
from src.role_features import Reader, M, WRITERS, HOME
from src.vertex_atlas import ids
from src.vertex_data import MODEL, load, ptr, titles
from src.vertex_study import verify
from src.wordpiece import Pieces

from .coincidence_fit import assets
from .swift_score import Index, file as swift_file
from .volume_data import full


def check(split):
    if split not in ("train", "val", "test"):
        raise ValueError("Check population")
    for item in (
        "ROLES",
        "ROLES-FIT",
        "ROLES-FEATURES",
        "TWINS-EXAM",
        "TWINS-TABLES",
        "TWINS-QUERY",
        "TWINS-DOCUMENT",
        "COINCIDENCE_PARAMETERS",
        "COINCIDENCE_FIT",
        "SWIFT_SCORE",
        "VERTICES-" + split.upper() + "_ASK",
        "VERTICES-" + split.upper() + "_DOCS",
        "VERTICES-" + split.upper() + "_CODES",
    ):
        verify(item + ".sha256")


def rows(key):
    with (RESULTS / f"role_{key}.csv").open() as f:
        return list(csv.DictReader(f))


def charge(b, **stuff):
    return dict(book=b, **stuff)


def samples_file(b):
    if b not in titles("train"):
        raise ValueError("Unseen books cannot train trees")
    return HOME / f"train-{b}.npz"


def nomination(host, index, qs):
    q = {
        "sse": index.tables["sse"].encode(qs, True),
        "gloss": index.tables["shimmer"].encode(qs, True),
    }
    data = host.request(qs, q, True).panel("combined", "pairs")
    x = np.ascontiguousarray(data.features("pairs").T, dtype="f")
    if (
        len(qs) != len(data.ids)
        or data.ids.shape[1] != M
        or x.shape != (M * len(qs), 90)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Changed static nominations")
    return data.ids, x


def predict(net, x):
    return net.predict(x, prediction_type="RawFormulaVal", thread_count=1)


class Writers:
    def __init__(self):
        from src.twins_read import Writer
        from src.twins_means import tables
        from src.twins_data import Tokenize

        pair = tables()
        self.cheap = {k: Writer(k, pair) for k in WRITERS if k != "original"}
        self.index = Index(["pairs"])
        self.tok = Pieces(MODEL)
        self.old = Tokenize()


class View:
    def __init__(self, b, writers):
        self.b = b
        self.writers = writers
        x = full(b)
        start = time.perf_counter()
        host = assets(b, ["combined"])
        self.ids, self.static = nomination(host, writers.index, x["questions"])
        self.baseline = predict(writers.index.models["pairs"], self.static).reshape(self.ids.shape)
        self.cost = np.asarray([len(t.split()) for t in x["docs"]], "i")[self.ids]
        logged = time.perf_counter()
        self.codes, self.p, dc = writers.tok.many(x["docs"])
        queries, _, qc = writers.tok.many(x["questions"], False)
        self.ask = queries.reshape(-1, 32)
        elapsed = time.perf_counter()
        np.testing.assert_array_equal(self.codes, ids(b))
        np.testing.assert_array_equal(self.p, ptr(b))
        np.testing.assert_array_equal(self.ask, writers.old.many(x["questions"]))
        changed = delta = 0
        if b not in titles("train"):
            with np.load(swift_file(b), allow_pickle=False) as t:
                changed = int(np.sum(self.ids != t["ids"]))
                if changed:
                    raise ValueError("Different proposal order")
                delta = float(np.max(np.abs(self.baseline - t["pairs"])))
                if delta > 1e-6:
                    raise ValueError("Different static prior")
        self.info = charge(
            b,
            n=len(queries) // 32,
            proposals=self.ids.size,
            positions=len(self.codes),
            docs=len(self.p) - 1,
            clipped=dc,
            questions_clipped=qc,
            changed=changed,
            delta=delta,
            static=logged - start,
            tokenize=elapsed - logged,
        )

    def inputs(self, key):
        if key == "original":
            return load(self.b), load(self.b, "ask")
        w = self.writers.cheap[key]
        return w.book(self.codes, self.p), w.ask(self.ask)

    def features(self, key, keep=None):
        start = time.perf_counter()
        book, q = self.inputs(key)
        index = Reader(book, self.p)
        ready = time.perf_counter()
        tmp = []
        votes = []
        for i, k in enumerate(self.ids):
            obs = index.probe(k, q[i], self.ask[i])
            tmp.append(obs.layer("relative"))
            if keep is None:
                votes.append(obs.role)
        a = np.vstack(tmp)
        local = obs.layer("local").shape[1]
        widths = (1, local, a.shape[1])
        if keep is not None:
            a = a[keep]
        if len(a) == 0 or not np.isfinite(a).all() or a.dtype != np.float32:
            raise ValueError("Incomplete statistics")
        bill = charge(
            self.b,
            writer=key,
            rows=len(a),
            asked=len(self.ids),
            docs=len(self.p) - 1,
            positions=len(book),
            local=local,
            relative=a.shape[1],
            size=book.nbytes,
            setup=ready - start,
            measure=time.perf_counter() - ready,
        )
        return a, widths, (np.stack(votes) if votes else None), bill
