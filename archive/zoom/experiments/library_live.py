"""Time individual replies on fresh texts, from embeddings through nested literal evidence."""

import argparse
import json
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
import orjson

from src.data import RESULTS
from src.index import BM
from src.library_policy import rank_local, search
from src.library_route import Gate, Titles
from src.library_search import MiniBook

from .clock_edition import sorted_prefix
from .common import write
from .dictionary_parity import load
from .library_choice import CONFIG, DEPTH
from .library_fit import path, reader
from .library_flat import combined
from .library_report import extract
from .library_route import GATE, HOME, original
from .literary_bert import PREFIX, Encoder
from .volume_data import titles

SUITE = {
    "bm": ("bm", 0),
    "bge": ("bge", 0),
    "rrf2": ("rrf2", 0),
    "rrf4": ("rrf4", 0),
    "top1": ("primary", 1),
    "top2": ("primary", 2),
    "top4": ("primary", 4),
    "full": ("primary", 0),
    "sum": ("primary", "sum"),
    "step": ("primary", "step"),
    "count": ("primary", "count"),
    "loose": ("primary", "count"),
    "cheap_1": ("cheap", 1),
    "cheap_2": ("cheap", 2),
    "cheap_4": ("cheap", 4),
    "cheap_all": ("cheap", 0),
    "cheap_step": ("cheap", "step"),
    "cheap": ("cheap", "count"),
    "terms": ("terms_flat", "count"),
    "terms_2": ("terms_flat", 2),
}
BASES = ("bm", "bge", "rrf2", "rrf4")


@dataclass
class Reply:
    views: dict
    readings: dict
    measure: dict


def respond(portions, segment, passages):
    """Render the ordered evidence at all five word limits. Verify text and address counts."""
    output = []
    index = portions[32]
    n = len(index)
    for mask in segment.values():
        u, v, w = np.nonzero(mask)
        addresses = index[u, w]
        count = np.bincount(u * mask.shape[1] + v, minlength=n * mask.shape[1])
        output.append((count.tolist(), [(int(i), passages[i]) for i in addresses]))
    return orjson.dumps(output)


class Host:
    def __init__(self, part):
        self.plan = json.loads(CONFIG.read_bytes())
        a = clock()
        docs, self.queries, _ = original(part, False)
        self.sizes = np.array(list(map(len, docs)))
        self.origin = np.r_[0, np.cumsum(self.sizes)]
        self.texts = [s for doc in docs for s in doc]
        self.words = np.array([len(s.split()) for s in self.texts], "i")
        t0 = clock()
        self.router = Gate.load(GATE)
        self.dictionary = Titles.from_text(docs)
        self.dictionary.save(HOME / f"serve-{part}.npz")
        t1 = clock()
        self.dictionary = Titles.load(HOME / f"serve-{part}.npz")
        t2 = clock()
        self.bm = BM(self.texts)
        t3 = clock()
        self.books = [MiniBook.load(path(j), "dense") for j in titles(part)]
        np.testing.assert_array_equal(np.concatenate([m.words for m in self.books]), self.words)
        t4 = clock()
        self.bank = {k: np.vstack([b.bank[k] for b in self.books]) for k in ("bge", "sse")}
        t5 = clock()
        self.sse = load("sse")
        t6 = clock()
        self.net = Encoder()
        t7 = clock()
        self.readers = {
            name: reader(self.plan[name]["mode"], self.plan[name]["context"])
            for name in {self.plan["primary"], self.plan["cheap"], "terms_flat"}
        }
        t8 = clock()
        bm = self.bm.matrix
        self.setup = dict(
            part=part,
            read=t0 - a,
            titles_write=t1 - t0,
            titles_read=t2 - t1,
            bm=t3 - t2,
            books_load=t4 - t3,
            assemble=t5 - t4,
            sse=t6 - t5,
            bge=t7 - t6,
            reader=t8 - t7,
            lex_bytes=bm.data.nbytes
            + bm.indices.nbytes
            + bm.indptr.nbytes
            + len(orjson.dumps(self.bm.vocab)),
            gate_bytes=(HOME / f"serve-{part}.npz").stat().st_size,
            source=len(orjson.dumps(self.texts)),
        )
        print(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in self.setup.items()},
            flush=True,
        )

    def serve(self, tag, questions):
        t0 = clock()
        mode, policy = SUITE[tag]
        n = len(questions)
        nb = len(self.books)
        if mode not in BASES:
            name = self.plan[mode] if mode in ("primary", "cheap") else mode
            spec = self.plan[name]
            method = spec["mode"]
            p, c = self.router.predict(self.dictionary, questions)
            model = self.readers[name]
        else:
            method = mode
        t1 = clock()
        q = {}
        if method in ("static", "dense", "rrf4"):
            q["sse"] = self.sse.encode(questions, True)
        if method in ("bge", "dense", "rrf2", "rrf4"):
            q["bge"] = self.net.embed([PREFIX + s for s in questions], 256)[0]
        if method in ("dense", "rrf4"):
            q["raw"] = self.net.embed(questions, 256)[0]
        t2 = clock()
        calls = 0
        local = 0.0
        opened = nb * n
        touched = n * int(self.origin[-1])
        worst = 0.0
        if mode in BASES:
            rows = []
            for b in range(0, n, 32):
                span = slice(b, b + 32)
                if mode == "bm":
                    idx = sorted_prefix(self.bm.score(questions[span]), 32)
                elif mode == "bge":
                    idx = sorted_prefix(q["bge"][span] @ self.bank["bge"].T, 32)
                else:
                    votes = [self.bm.score(questions[span]), q["bge"][span] @ self.bank["bge"].T]
                    if mode == "rrf4":
                        votes.extend(
                            [
                                q["sse"][span] @ self.bank["sse"].T,
                                q["raw"][span] @ self.bank["bge"].T,
                            ]
                        )
                    idx = combined(votes, 32)[mode]
                rows.append(idx)
            x = np.vstack(rows)
            out = {k: x[:, :k] for k in DEPTH}
        else:

            def lookup(book, rows):
                nonlocal calls, local
                t = clock()
                text = [questions[r] for r in rows]
                features = self.books[book].lookup(
                    text, {k: v[rows] for k, v in q.items()}, method, context=spec["context"]
                )
                answer = rank_local(features, model, self.origin[book])
                calls += 1
                local += clock() - t
                return answer

            if policy == 1:
                which = p.argmax(1)
                x = np.empty((n, 32), "i")
                for book in np.unique(which):
                    group = np.where(which == book)[0]
                    x[group] = lookup(book, group)[0][:, :32]
                out = {k: x[:, :k] for k in DEPTH}
                opened = n
                touched = int(self.sizes[which].sum())
            else:
                reply = search(
                    p,
                    c,
                    self.sizes,
                    lookup,
                    spec["scale"],
                    spec["blend"],
                    DEPTH,
                    nb if policy == 0 else policy,
                    0.001 if tag == "loose" else 0.0,
                )
                out = reply.views
                opened = int(reply.opened.sum())
                touched = int(reply.work.sum())
                worst = reply.gap.max()
        t3 = clock()
        readings = extract(out[32], self.words)
        encoded = respond(out, readings, self.texts)
        t4 = clock()
        return Reply(
            out,
            readings,
            dict(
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
                gap=worst,
                calls=calls,
                bytes=len(encoded),
            ),
        )


def stage(name):
    if name not in ("pilot", "test", "smoke"):
        raise ValueError(name)
    return "test" if name == "test" else "val"


def work(name):
    part = stage(name)
    h = Host(part)
    label = "library_live_" + name
    write(label + "_setup", [h.setup])
    qs = h.queries if name == "test" else h.queries[: (128 if name == "pilot" else 9)]
    for tag in ("bge", "bm", "cheap", "count", "terms", "rrf2"):
        h.serve(tag, ["What might a visitor discover in this story?", "What did she learn?"])
    rng = np.random.default_rng(99821)
    logs = []
    outputs = {}
    for lo in range(0, len(qs), 128):
        ask = qs[lo : lo + 128]
        block = {}
        for i, k in enumerate(rng.permutation(list(SUITE))):
            a = h.serve(str(k), ask)
            row = dict(offset=lo, position=i, **a.measure)
            logs.append(row)
            print(lo, k, round(row["total"], 3), row["opened"], round(row["gap"], 7), flush=True)
            block[k] = a
            for level in DEPTH:
                outputs.setdefault(k + "_" + str(level), []).append(a.views[level])
        for fixed, adaptive in (
            ("full", ("count", "sum", "step")),
            ("cheap_all", ("cheap", "cheap_step")),
        ):
            for m in adaptive:
                for k in DEPTH:
                    np.testing.assert_array_equal(block[m].views[k], block[fixed].views[k])
                for k in block[m].readings:
                    np.testing.assert_array_equal(block[m].readings[k], block[fixed].readings[k])
        write(label + "_blocks", logs)
    np.savez_compressed(
        RESULTS / (label + "_predictions.npz"), **{k: np.vstack(v) for k, v in outputs.items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("smoke", "pilot", "test"))
    work(p.parse_args().phase)
