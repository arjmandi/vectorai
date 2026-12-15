"""Mixed live request trial. Use current title text indices but no question cache."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.library_direct import Scalar, leaf_bound, retrieve
from src.library_route import posterior
from src.source_query import Terms, selected

from .adapter_live import WARM, Service, respond, stage
from .adapter_score import MASS
from .common import write
from .lexicon_fit import dest, file, pretrained, projection
from .lexicon_scores import PLAN
from .library_report import extract
from .volume_data import titles

LOCAL = (
    "bge_heat",
    "bge_long",
    "bge_short",
    "bge_one",
    "bge_combined",
    "transfer",
    "diffuse",
    "sse_heat",
    "static",
)
CHECK = ("bge_heat", "bge_long", "sse_heat", "transfer", "diffuse")
MATCH = (
    "count_original",
    "dual_original",
    "count_same",
    "dual_fast",
    "raw_copy_fast",
    "raw_best_fast",
    "static_fast",
    "static_same",
)
SUITE = (
    *MATCH,
    *(k + "_fast" for k in LOCAL if k != "static"),
    *(k + "_same" for k in CHECK),
    "neighborhood_fast",
)
PRIMARY = "bge_heat_fast"


def local(tag):
    return {"neighborhood": "static"}.get(tag, tag)


class Field(Service):
    def __init__(self, part):
        super().__init__(part)
        cfg = json.loads(PLAN.read_bytes())
        assert cfg["winner"] == "bge_heat" and set(cfg.values()) <= set(LOCAL)
        self.storage = []
        self.table = []
        self.model = {}
        self.bound = {}
        for j, b in zip(titles(part), self.books, strict=True):
            params = {}
            filters = {}
            for method in LOCAL:
                key, steps = selected(method)
                for k in steps:
                    if (key, k) in params:
                        continue
                    src = file(j, key, k)
                    t = clock()
                    params[key, k] = np.load(src)
                    self.record("table", j, key, k, t, src)
                if (method.endswith("_heat") or method == "diffuse") and key not in filters:
                    src = projection(j, key)
                    t = clock()
                    filters[key] = np.load(src)
                    self.record("filter", j, key, 0, t, src)
            self.table.append(Terms(b, params, filters))
        for method in LOCAL:
            t = clock()
            self.model[method] = pretrained(method)
            self.bound[method] = leaf_bound(self.model[method])
            self.record("reader", -1, method, -1, t, dest(method))

    def record(self, kind, book, model, step, t, src):
        self.storage.append(
            dict(
                kind=kind,
                book=book,
                model=model,
                step=step,
                seconds=clock() - t,
                bytes=src.stat().st_size if src.is_file() else 0,
            )
        )

    def serve(self, tag, questions):
        if tag in MATCH:
            return super().serve(tag, questions)
        method, version = tag.rsplit("_", 1)
        role = local(method)
        assert role in LOCAL and version in ("same", "fast")
        fast = version == "fast"
        t0 = clock()
        p = posterior((self.dictionary.fields(questions) @ self.router.coef) * self.router.rate)
        t1 = clock()
        v = self.sse.encode(questions, True)
        t2 = clock()
        calls = 0
        billed = 0.0

        def lookup(book, rows):
            nonlocal billed, calls
            start = clock()
            calls += 1
            q = [questions[i] for i in rows]
            a = self.table[book].request(q, v[rows], fast)
            ids, s = a.scores(role, self.model[role], self.origin[book])
            billed += clock() - start
            return ids, s

        z = retrieve(p, lookup, Scalar(1.0, 0.0), self.bound[role], mass=MASS)
        views = {k: z.ids[:, :k] for k in (8, 32)}
        t3 = clock()
        text = respond(views, extract(views[32], self.words), self.texts)
        t4 = clock()
        return views, dict(
            method=tag,
            n=len(questions),
            total=t4 - t0,
            gate=t1 - t0,
            queries=t2 - t1,
            search=t3 - t2,
            local=billed,
            output=t4 - t3,
            opened=int(z.opened.sum()),
            touched=int((z.touched @ self.sizes).sum()),
            calls=calls,
            bytes=len(text),
            raw=0,
            prefix=0,
            tokens=0,
            digest=hashlib.sha256(text).hexdigest(),
        )


def execute(phase):
    host = Field(stage(phase))
    label = "lexicon_live_" + phase
    write(label + "_setup", [host.setup])
    write(label + "_loads", host.storage)
    questions = host.queries if phase == "test" else host.queries[: 128 if phase == "pilot" else 9]
    for k in (
        "bge_heat_fast",
        "static_same",
        "count_original",
        "raw_copy_fast",
        "raw_best_fast",
        "transfer_same",
        "sse_heat_same",
    ):
        host.serve(k, list(WARM))
    rng = np.random.default_rng(6251106)
    outputs = {}
    charges = []
    for lo in range(0, len(questions), 128):
        ask = questions[lo : lo + 128]
        for ordinal, k in enumerate(rng.permutation(SUITE).tolist()):
            views, c = host.serve(k, ask)
            charges.append(dict(offset=lo, position=ordinal, **c))
            for level in views:
                outputs.setdefault(k + "_" + str(level), []).append(views[level])
            print(lo, k, round(c["total"], 3), c["tokens"], flush=True)
        write(label + "_blocks", charges)
    np.savez_compressed(
        RESULTS / (label + "_predictions.npz"), **{k: np.vstack(a) for k, a in outputs.items()}
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        execute(job)
