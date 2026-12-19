"""Frozen retrieval on all tasks. This module has no use for relevance labels."""

import sys
from time import perf_counter as clock

import numpy as np
from scipy import sparse

from src.bekko import Bekko
from src.coincident_reader import BAND, CONTEXT, FAMILY, GLOSS, METHODS, PositionBook
from src.coincident_text import Words
from src.index import BM
from src.library_search import MiniBook
from src.nano_order import check, fuse, ranking, rerank
from src.source_query import heat_dict
from src.static_tables import normalize, similarity

from . import nano_data as data
from .coincidence_fit import read
from .coincidence_scores import CHOICES
from .common import write
from .dictionary_parity import load
from .volume_data import full, titles

WIDTH = 512
TABLES = ("sse", "shimmer", "potion", "mrl", "bekko")
STATIC = ("lexical", "bekko", "sse", "shimmer")
DENSE = STATIC + ("bge",)
FUSIONS = dict(
    two=STATIC[:2], three=STATIC[:3], static=STATIC, dense=("lexical", "bge"), hybrid=DENSE
)
for family, init in (("static", STATIC), ("hybrid", DENSE)):
    for key in ("direct", "distance", "pairs"):
        FUSIONS[family + "_" + key] = init + ("combined_" + key,)
FUSIONS["static_potion"] = STATIC + ("potion",)
FUSIONS["hybrid_plain"] = DENSE + ("raw",)
for variant in ("direct", "subsets"):
    FUSIONS["hybrid_together_" + variant] = DENSE + ("together_" + variant,)


def save(name):
    return data.HOME / (name + "-rank.npz")


def size(t):
    if sparse.issparse(t):
        return t.indptr.nbytes + t.data.nbytes + t.indices.nbytes
    return t.nbytes


def parity(t):
    import torch

    qs = full(0)["questions"][:32] + ["", "  ", "[UNK] words words? 4x"]
    docs = full(0)["docs"][:384] + ["", "fox " * 33000]
    rows = []
    for width in (256, 512, 1024):

        def direct(texts, width=width):
            tokens = t.tokens(texts)
            v = np.unique([a for row in tokens for a in row])
            table = torch.from_numpy(t.weights[v, :width].astype("f"))
            flat = np.searchsorted(v, np.array([a for row in tokens for a in row]))
            offsets = torch.tensor(np.r_[0, np.cumsum([len(x) for x in tokens[:-1]])])
            x = torch.nn.functional.embedding_bag(
                torch.from_numpy(flat).long(), table, offsets, mode="mean"
            )
            return torch.nn.functional.normalize(x, dim=1).numpy()

        ref = similarity(direct(qs), direct(docs))
        z = similarity(t.encode(qs, width), t.encode(docs, width))
        rows.append(
            dict(
                width=width,
                pairs=ref.size,
                error=abs(z - ref).max(),
                changed=(z.argmax(1) != ref.argmax(1)).sum(),
            )
        )
    write("nano_parity", rows)
    assert max(r["error"] for r in rows) < 1e-5 and not any(r["changed"] for r in rows)


def training():
    def normal(t):
        return " ".join(t.casefold().split())

    items = [full(j) for j in titles("train")]
    texts = {normal(t) for item in items for k in ("questions", "docs") for t in item[k]}

    def count(rows):
        return sum(normal(t) in texts for t in rows)

    return count


class Corpus:
    def __init__(self, b, tables, trees, seen):
        self.b = b
        self.tables = tables
        self.trees = trees
        self.ranks = {}
        self.diag = dict(
            task=b.name,
            documents=len(b.corpus),
            queries=len(b.questions),
            empty=sum(not s.strip() for s in b.corpus),
            overlap_queries=seen(b.questions),
            overlap_texts=seen(b.corpus),
        )
        self.rows = {}
        self.keys = {}
        self.q = {}
        self.d = {}

    def clock(self, key, build=0, query=0, rank=0, mem=0, load=0):
        self.rows[key] = dict(build=build, query=query, rank=rank, mem=mem, load=load)

    def enroll(self, key, ids, parts):
        self.keys[key] = set(parts)
        assert ids.shape == (len(self.b.questions), WIDTH)
        self.ranks[key] = check(ids, len(self.b.corpus)).astype("i")

    def index(self):
        b = self.b
        self.clock("supplied")
        self.enroll("supplied", np.array(b.supplied())[:, :WIDTH], ["supplied"])
        a = clock()
        lex = BM(b.corpus)
        u = clock()
        ids = ranking(lex.score(b.questions), WIDTH)
        self.clock("lexical", u - a, 0, clock() - u, size(lex.matrix))
        self.enroll("lexical", ids, ["lexical"])
        for k in TABLES:
            t, opening = self.tables[k]
            a = clock()
            d = t.encode(b.corpus)
            u = clock()
            q = t.encode(b.questions) if k == "bekko" else t.encode(b.questions, True)
            h = clock()
            ids = ranking(similarity(q, d), WIDTH)
            r = clock()
            self.clock(k, u - a, h - u, 0, size(d), opening)
            self.clock(k + "_rank", rank=r - h)
            self.enroll(k, ids, [k, k + "_rank"])
            if k in ("sse", "shimmer"):
                self.q[k] = q
                self.d[k] = d
            if k == "bekko":
                a = clock()
                d = normalize(d[:, :512])
                tr = clock()
                v = normalize(q[:, :512])
                h = clock()
                s = ranking(similarity(v, d), WIDTH)
                self.clock(
                    "bekko512",
                    self.rows[k]["build"] + tr - a,
                    self.rows[k]["query"] + h - tr,
                    clock() - h,
                    size(d),
                    opening,
                )
                self.enroll("bekko512", s, ["bekko512"])
        with np.load(data.path(b.name)) as f:
            d = f["d"]
            self.d["bge"] = d
            for key, variant in (("raw", "plain"), ("bge", "instruction")):
                q = f[key]
                if key == "raw":
                    self.q[key] = q
                a = clock()
                ids = ranking(similarity(q, d), WIDTH)
                r = clock()
                self.clock(key, float(f["build"]), float(f[variant]), 0, size(d), float(f["load"]))
                self.clock(key + "_rank", rank=r - a)
                self.enroll(key, ids, [key, key + "_rank"])

    def book(self):
        qs, docs = self.b.questions, self.b.corpus
        a = clock()
        base = MiniBook.build(docs, {"sse": self.d["sse"], "bge": self.d["bge"]})
        u = clock()
        w = Words.compile(base, docs)
        h = clock()
        v = self.d["shimmer"].astype("f").T.tocsr()
        v.eliminate_zeros()
        v.sort_indices()
        z = clock()
        f = heat_dict(self.d["sse"])
        end = clock()
        self.clock(
            "lex_index",
            build=u - a,
            mem=sum(size(t) for t in base.saved.values()) + size(base.words),
        )
        self.clock("positions", build=h - u, mem=size(w.idx) + size(w.ptr) + size(w.weights))
        self.clock("transpose", build=z - h)
        self.clock("filters", build=end - z, mem=size(f))
        keys = {"sse": self.q["sse"], "raw": self.q["raw"], "gloss": self.q["shimmer"]}
        for family in FAMILY:
            common = ["sse", "lex_index"]
            if family in BAND:
                common += ["filters"]
            if family in GLOSS:
                common += ["shimmer", "transpose"]
            if family in CONTEXT:
                common += ["raw"]
            # Use a fresh request and panel per fit. Do not share query work across arms.
            for method in METHODS:
                k = family + "_" + method
                tree, opening = self.trees[k]
                a = clock()
                host = PositionBook(
                    base,
                    None if method == "direct" else w,
                    v if family in GLOSS else None,
                    f if family in BAND else None,
                )
                r = clock()
                x = host.request(qs, keys, fast=True)
                panel = x.panel(family, method, WIDTH)
                vals = panel.rank(method, tree)
                ids = rerank(panel.ids, vals)
                e = clock()
                self.clock(k, build=r - a, rank=e - r, load=opening)
                self.enroll(k, ids, [k, *common] + ([] if method == "direct" else ["positions"]))
                if k == "combined_pairs":
                    ptr, idx = x.active
                    n = []
                    for i in range(len(qs)):
                        j = idx[ptr[i] : ptr[i + 1]]
                        active = np.unique(j[j >= 0])
                        n.append((w.weights[active] > 0).sum())
                    self.diag.update(types=max(n), capped=sum(i > 80 for i in n))

    def result(self):
        self.index()
        self.book()
        for key, inputs in FUSIONS.items():
            a = clock()
            ranks = fuse([self.ranks[k] for k in inputs], len(self.b.corpus))
            self.clock(key, rank=clock() - a)
            active = {p for k in inputs for p in self.keys[k]}
            self.enroll(key, ranks, [key, *sorted(active)])
        np.savez(save(self.b.name), **self.ranks)
        return [
            dict(
                task=self.b.name,
                model=k,
                **{
                    c: sum(self.rows[item][c] for item in sorted(usage))
                    for c in ("build", "query", "rank", "mem", "load")
                },
            )
            for k, usage in self.keys.items()
        ]


def run(smoke=False):
    import torch

    torch.set_num_threads(2)
    seen = training()
    tables = {}
    for k in TABLES:
        s = clock()
        model = Bekko(data.HOME / "bekko") if k == "bekko" else load(k)
        tables[k] = (model, clock() - s)
    parity(model)
    trees = {}
    for k in CHOICES:
        a = clock()
        m = read(k)
        trees[k] = (m, clock() - a)
    times = []
    checks = []
    for tag in data.DOMAINS:
        if not data.path(tag).exists():
            if smoke:
                continue
            raise FileNotFoundError(tag)
        a = clock()
        obj = Corpus(data.load(tag), tables, trees, seen)
        times.extend(obj.result())
        checks.append(obj.diag)
        print(tag, round(clock() - a, 2), len(obj.keys), obj.diag["capped"], flush=True)
        del obj
        if smoke:
            break
    if not smoke:
        write("nano_ledger", times)
        write("nano_domains", checks)


if __name__ == "__main__":
    run("smoke" in sys.argv)
