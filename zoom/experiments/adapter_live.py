"""Fresh, mixed question batches with original, reordered and matrix-product controls."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.call_query import allocate, features
from src.data import RESULTS
from src.library_direct import Scalar, leaf_bound, retrieve
from src.library_policy import rank_local, search
from src.library_route import posterior
from src.library_search import order, take
from src.quick_book import Compact

from .adapter_route import CHOICE, load
from .adapter_score import MASS, projections, transform
from .common import write
from .library_live import PREFIX, Host, respond, stage
from .library_report import extract

PRIMARY = ("count", "dual", "static", "raw_copy", "raw_best")
EXTRA = ("raw_flow", "bge_best", "sse_best", "chosen", "middle")
SUITE = tuple(
    f"{k}_{version}"
    for version in ("original", "same", "fast")
    for k in (PRIMARY if version == "original" else (*PRIMARY, *EXTRA))
)
WARM = ("What does the newspaper tell the boy about the weather?", "Why did the visitor look up?")


class Ready(Compact):
    def signals(self, qs, q, style, fast=False):
        if style == "dense" and q["raw"] is q["bge"]:
            out = super().signals(qs, q, "static", fast)
            d = self.book.bank["bge"]
            v = q["raw"]
            out["bge"] = out["raw"] = (
                v @ d.T if fast else np.einsum("nd,md->nm", v, d, optimize=False)
            )
            return out
        return super().signals(qs, q, style, fast)


class Service(Host):
    def __init__(self, phase):
        super().__init__(phase)
        a = clock()
        self.fast = [Ready(b) for b in self.books]
        b = clock()
        self.maps = projections()
        c = clock()
        self.choice = json.loads(CHOICE.read_text())
        self.pricer = load()
        d = clock()
        self.bounds = {k: leaf_bound(self.readers[k]) for k in ("dense", "static_flat")}
        self.setup.update(native=b - a, projection=c - b, pricing=d - c)

    def serve(self, tag, questions):
        role, version = tag.rsplit("_", 1)
        if tag not in SUITE:
            raise ValueError(tag)
        t0 = clock()
        n = len(questions)
        is_adaptive = role in ("chosen", "middle")
        if role == "count" or is_adaptive:
            p, c = self.router.predict(self.dictionary, questions)
        else:
            p = posterior((self.dictionary.fields(questions) @ self.router.coef) * self.router.rate)
            c = None
        if is_adaptive:
            rule = self.choice[role]
            amount = self.pricer.score(features(questions, p, c, self.sizes), rule["kind"])
            use = allocate(amount, rule["rate"])
            roles = {rule["model"]: np.flatnonzero(use), "static": np.flatnonzero(~use)}
        else:
            roles = {"dual" if role == "count" else role: np.arange(n)}
        t1 = clock()
        queries = {"sse": self.sse.encode(questions, True)}
        groups = []
        raw = prefix = tokens = 0
        for key, rows in roles.items():
            if not len(rows):
                continue
            qs = [questions[k] for k in rows]
            q = {"sse": queries["sse"][rows]}
            if key == "dual" or key.startswith("raw_"):
                q["raw"], length = self.net.embed(qs, 256)
                raw += len(rows)
                tokens += int(length.sum())
            if key == "dual" or key.startswith("bge_"):
                q["bge"], length = self.net.embed([PREFIX + u for u in qs], 256)
                prefix += len(rows)
                tokens += int(length.sum())
            groups.append((key, rows, qs, transform(key, q, self.maps)))
        t2 = clock()
        opened = touched = calls = 0
        local = 0.0
        views = {k: np.empty((n, k), "i") for k in (8, 32)}
        for key, owner, qs, q in groups:
            style = "static" if key == "static" else "dense"
            context = style == "dense"
            source = "dense" if context else "static_flat"
            model = self.readers[source]

            def lookup(book, rows, q=q, qs=qs, model=model, style=style, context=context, key=key):
                nonlocal calls, local
                t = clock()
                calls += 1
                text = [qs[u] for u in rows]
                vec = {k: v[rows] for k, v in q.items() if not (k == "bge" and key == "raw_copy")}
                if key == "raw_copy":
                    vec["bge"] = vec["raw"]
                if version == "original":
                    offer = self.books[book].lookup(text, vec, style, context=context)
                    ans = rank_local(offer, model, self.origin[book])
                else:
                    ids, x = self.fast[book].lookup(
                        text, vec, style, context=context, fast=version == "fast"
                    )
                    rank = model.predict(
                        x, prediction_type="RawFormulaVal", thread_count=2
                    ).reshape(ids.shape)
                    pos = order(rank, None if role == "count" else 32)
                    ans = take(ids, pos).astype("i") + self.origin[book], take(rank, pos)
                local += clock() - t
                return ans

            if role == "count":
                z = search(
                    p,
                    c,
                    self.sizes,
                    lookup,
                    self.plan[source]["scale"],
                    self.plan[source]["blend"],
                    (8, 32),
                    "count",
                )
                views = z.views
                opened = int(z.opened.sum())
                touched = int(z.work.sum())
                if z.gap.max() > 0:
                    raise ArithmeticError("Unresolved charge")
            else:
                z = retrieve(p[owner], lookup, Scalar(1.0, 0.0), self.bounds[source], mass=MASS)
                for k in views:
                    views[k][owner] = z.ids[:, :k]
                opened += int(z.opened.sum())
                touched += int((z.touched @ self.sizes).sum())
        t3 = clock()
        read = extract(views[32], self.words)
        text = respond(views, read, self.texts)
        t4 = clock()
        charges = dict(
            method=tag,
            n=n,
            total=t4 - t0,
            gate=t1 - t0,
            queries=t2 - t1,
            search=t3 - t2,
            local=local,
            output=t4 - t3,
            opened=opened,
            touched=touched,
            calls=calls,
            bytes=len(text),
            raw=raw,
            prefix=prefix,
            tokens=tokens,
            digest=hashlib.sha256(text).hexdigest(),
        )
        return views, charges


def execute(phase):
    host = Service(stage(phase))
    label = "adapter_live_" + phase
    write(label + "_setup", [host.setup])
    qs = host.queries if phase == "test" else host.queries[: 128 if phase == "pilot" else 9]
    for k in (
        "count_original",
        "raw_copy_same",
        "dual_fast",
        "static_fast",
        "chosen_same",
        "raw_best_original",
        "middle_fast",
    ):
        host.serve(k, list(WARM))
    rng = np.random.default_rng(5919467)
    outputs = {}
    logs = []
    checks = []
    for lo in range(0, len(qs), 128):
        ask = qs[lo : lo + 128]
        block = {}
        for ordinal, k in enumerate(rng.permutation(SUITE).tolist()):
            v, c = host.serve(k, ask)
            block[k] = v, c
            logs.append(dict(offset=lo, position=ordinal, **c))
            for level in v:
                outputs.setdefault(k + "_" + str(level), []).append(v[level])
            print(lo, k, round(c["total"], 3), c["tokens"], flush=True)
        for k in (*PRIMARY, *EXTRA):
            ref = k + ("_original" if k in PRIMARY else "_same")
            orig, entry = block[ref]
            for tag in (k + "_same", k + "_fast"):
                response, bill = block[tag]
                for b in response:
                    first = orig[b]
                    second = response[b]
                    changes = (first != second).any(1)
                    ids = (np.sort(first, axis=1) != np.sort(second, axis=1)).any(1)
                    checks.append(
                        dict(
                            offset=lo,
                            n=len(ask),
                            model=tag,
                            base=ref,
                            level=b,
                            ordered=changes.sum(),
                            membership=ids.sum(),
                            text=int(entry["digest"] != bill["digest"]) if b == 32 else 0,
                        )
                    )
        write(label + "_blocks", logs)
        write(label + "_parity", checks)
    np.savez_compressed(
        RESULTS / (label + "_predictions.npz"), **{k: np.vstack(a) for k, a in outputs.items()}
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        execute(job)
