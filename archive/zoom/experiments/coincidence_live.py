"""Independent text calls for the chosen word-level, term-only and contextual methods."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.coincident_reader import CONTEXT, GLOSS, PositionBook
from src.coincident_text import Words, read_sparse
from src.data import RESULTS
from src.library_direct import Scalar, leaf_bound, retrieve
from src.library_route import posterior
from src.source_query import Terms

from .adapter_live import WARM, Service, respond, stage
from .coincidence_data import file
from .coincidence_fit import dest, read
from .coincidence_scores import PLAN, parts
from .common import write
from .dictionary_parity import load
from .lexicon_fit import pretrained, projection
from .library_report import extract
from .volume_data import titles

MATCH = (
    "count_original",
    "count_same",
    "dual_original",
    "dual_fast",
    "raw_copy_fast",
    "raw_best_fast",
    "static_fast",
    "static_same",
)
PRIOR = "diffuse_fast"


def suite(plan):
    chosen = set()
    same = set()
    for name, p in plan.items():
        chosen.add(p["full"])
        if not name.endswith("_winner"):
            chosen.add(p["short"])
        if name in ("static", "context", "static_interval", "context_interval"):
            same.add(p["full"])
        if name.endswith("_interval"):
            k, _, d = parts(p["full"])
            chosen.update(f"{k}_{j}_{d}" for j in ("direct", "distance", "pairs"))
    return (
        *MATCH,
        PRIOR,
        *(k + "_fast" for k in sorted(chosen)),
        *(k + "_same" for k in sorted(same)),
    )


class Local(Service):
    def __init__(self, part, models):
        super().__init__(part)
        self.storage = []
        self.positions = []
        self.prior = []
        self.models = {}
        self.bounds_local = {}
        t = clock()
        self.expansion = load("shimmer")
        self.save("expansion", -1, "shimmer", t)
        for j, b in zip(titles(part), self.books, strict=True):
            t = clock()
            h = np.load(projection(j, "sse"))
            self.save("filter", j, "sse", t, h.nbytes)
            w = Words.load(file(j, "word"))
            z = read_sparse(file(j, "semantic"))
            t = clock()
            probe = PositionBook(b)
            base = clock() - t
            t = clock()
            from src.coincidence import positional

            probe.positional = positional(w)
            self.save("word", j, "word", t)
            t = clock()
            from src.native import extension

            probe.gloss = extension("quick_book").Dictionary(
                z.indptr, z.indices, z.data, z.shape[1]
            )
            self.save("semantic", j, "gloss", t)
            probe.filters = h
            self.positions.append(probe)
            self.prior.append(Terms(b, {}, {"sse": h}))
            self.storage.append(dict(kind="base", book=j, model="plain", seconds=base, bytes=0))
        for key in sorted(models):
            t = clock()
            self.models[key] = read(key)
            self.bounds_local[key] = leaf_bound(self.models[key])
            self.save("reader", -1, key, t, dest(key).stat().st_size)
        t = clock()
        self.models["diffuse"] = pretrained("diffuse")
        self.bounds_local["diffuse"] = leaf_bound(self.models["diffuse"])
        self.save("reader", -1, "diffuse", t)

    def save(self, kind, book, model, t, size=0):
        self.storage.append(
            dict(kind=kind, book=book, model=model, seconds=clock() - t, bytes=size)
        )

    def priced(self, tag, questions):
        if tag in MATCH:
            return super().serve(tag, questions)
        label, version = tag.rsplit("_", 1)
        if tag == PRIOR:
            role = "diffuse"
            fam, method, level = "band", "direct", 512
        else:
            fam, method, level = parts(label)
            role = fam + "_" + method
        fast = version == "fast"
        t0 = clock()
        p = posterior((self.dictionary.fields(questions) @ self.router.coef) * self.router.rate)
        t1 = clock()
        q = {"sse": self.sse.encode(questions, True)}
        raw = tokens = 0
        if fam in GLOSS:
            q["gloss"] = self.expansion.encode(questions, True)
        if fam in CONTEXT:
            q["raw"], length = self.net.embed(questions, 256)
            raw = len(questions)
            tokens = int(length.sum())
        t2 = clock()
        costs = 0.0
        calls = 0

        def lookup(book, rows):
            nonlocal costs, calls
            t = clock()
            calls += 1
            text = [questions[i] for i in rows]
            if role == "diffuse":
                v = self.prior[book].request(text, q["sse"][rows], fast)
                out = v.scores(role, self.models[role], self.origin[book])
            else:
                x = {k: a[rows] for k, a in q.items()}
                r = self.positions[book].request(text, x, fast)
                out = r.panel(fam, method, level).choices(
                    method, self.models[role], self.origin[book]
                )
            costs += clock() - t
            return out

        z = retrieve(p, lookup, Scalar(1.0, 0.0), self.bounds_local[role], mass=0.9)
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
            local=costs,
            output=t4 - t3,
            opened=int(z.opened.sum()),
            touched=int((z.touched @ self.sizes).sum()),
            calls=calls,
            bytes=len(text),
            raw=raw,
            prefix=0,
            tokens=tokens,
            digest=hashlib.sha256(text).hexdigest(),
        )


def execute(phase):
    config = json.loads(PLAN.read_bytes())
    suite_names = suite(config)
    models = {k.rsplit("_", 2)[0] for k in suite_names if k not in MATCH and k != PRIOR}
    host = Local(stage(phase), models)
    name = "coincidence_live_" + phase
    write(name + "_setup", [host.setup])
    write(name + "_loads", host.storage)
    questions = host.queries if phase == "test" else host.queries[: 128 if phase == "pilot" else 9]
    for k in (
        "static_same",
        "count_original",
        "raw_copy_fast",
        PRIOR,
        config["static"]["full"] + "_fast",
        config["context_interval"]["full"] + "_same",
        config["together_winner"]["full"] + "_fast",
    ):
        host.priced(k, list(WARM))
    rng = np.random.default_rng(2164880)
    outputs = {}
    charges = []
    for lo in range(0, len(questions), 128):
        ask = questions[lo : lo + 128]
        for ordinal, k in enumerate(rng.permutation(suite_names).tolist()):
            views, c = host.priced(k, ask)
            charges.append(dict(offset=lo, position=ordinal, **c))
            for level in views:
                outputs.setdefault(k + "_" + str(level), []).append(views[level])
            print(lo, k, round(c["total"], 3), c["tokens"], flush=True)
        write(name + "_blocks", charges)
    np.savez_compressed(
        RESULTS / (name + "_predictions.npz"), **{k: np.vstack(a) for k, a in outputs.items()}
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        execute(job)
