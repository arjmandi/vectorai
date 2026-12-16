"""Independent book requests with shared first-stage weights and optional reveals."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from .last_live import query
from .native import extension
from .rapid import coefficient, ranking
from .rapid_service import BM, DIRECT, FULL, Reply, fixed
from .river import FIXED, LOCAL, STATIC, M, Plan, acquire
from .role_features import focus, summarize
from .static_tables import normalize

DEPTHS = (32, 64, 128, 256, M)
LAYERS = ("faces_relative", "vector_relative", "original_relative", "static_relative")
TEACHER = LAYERS[2]
SIMPLE = "refit_reference"
REPLICATE = "faces_reference"
SOURCES = ("direct", "pairs")
QUICK = tuple(f"{name}_{k}" for name in SOURCES for k in DEPTHS)


def options(changes, rival):
    ranks = BM, FULL, DIRECT, fixed("original", "relative"), rival
    lookup = {p.name: p for p in ranks}
    for p in FIXED + changes:
        lookup[p.name] = p
    lookup.update({p: p for p in (*QUICK, SIMPLE, REPLICATE, *LAYERS)})
    return lookup


def issues(b, n, size):
    if n < 1 or size < 1:
        raise ValueError("Check number of requests")
    rng = np.random.default_rng(7448 + b)
    cases = rng.permutation(n)
    trials = [rng.permutation(size) for _ in cases]
    for r, stride in enumerate((1, -1)):
        for i in cases[::stride]:
            for ordinal, j in enumerate(trials[i][::stride]):
                yield r, int(i), int(j), ordinal


def compile_tree(model):
    """Export the exact binary thresholds and leaves. Six tests per tree, padded if shorter."""
    if model.get_scale_and_bias() != (1.0, 0.0):
        raise ValueError("Use unscaled tree outputs")
    with TemporaryDirectory() as td:
        target = Path(td) / "tree.json"
        model.save_model(str(target), format="json")
        d = json.loads(target.read_text())
    width = len(model.feature_names_)
    borders = model.get_borders()
    leaf = model.get_leaf_values()
    n = model.tree_count_
    keys = np.zeros((n, 6), "i")
    cuts = np.full((n, 6), np.finfo("f").max, "f")
    values = np.zeros((n, 64), float)
    off = 0
    if len(d["oblivious_trees"]) != n:
        raise ValueError("Mismatched tree count")
    for j, t in enumerate(d["oblivious_trees"]):
        splits = t.get("splits") or ()
        count = 1 << len(splits)
        if count > 64 or count != len(t["leaf_values"]):
            raise ValueError("Unsupported tree depth")
        values[j, :count] = leaf[off : off + count]
        off += count
        for bit, split in enumerate(splits):
            if split["split_type"] != "FloatFeature":
                raise ValueError("Only numeric inputs")
            i = split["float_feature_index"]
            if d["features_info"]["float_features"][i]["flat_feature_index"] != i:
                raise ValueError("Unsupported column order")
            keys[j, bit] = i
            cuts[j, bit] = split["border"]
            if cuts[j, bit] not in np.asarray(borders[i], "f"):
                raise ArithmeticError("Cut changed")
    if len(leaf) != off:
        raise ArithmeticError("Leaf mismatch")
    return extension("river").Forest(width, keys, cuts, values)


@dataclass
class Sparse:
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray


def counted(table, text):
    row = table.t.encode(text, add_special_tokens=False).ids
    if table.unk is not None:
        row = [k for k in row if k != table.unk]
    if table.name == "shimmer":
        row = row[: table.config["max_length"]]
    amount = Counter(row)
    ids = np.asarray(sorted(amount), dtype="i")
    w = np.fromiter((amount[j] for j in ids), "f", len(ids))
    return ids, w


def encode(tables, s, original):
    """One query without creating a scipy sparse object per embedding."""
    doc = tables["sse"]
    gloss = tables["shimmer"]
    if original:
        return {"sse": doc.encode([s], True), "gloss": gloss.encode([s], True)}
    ids, counts = counted(doc, s)
    x = (counts[:, None] * doc.weights[ids]).sum(0, keepdims=True)
    x /= max(1.0, float(counts.sum()))
    raw = doc.layers
    x = raw["dyt.beta"] * np.tanh(x * raw["dyt.alpha"] + raw["dyt.bias"])
    ids, counts = counted(gloss, s)
    v = np.sqrt(counts) * gloss.query[ids]
    return {
        "sse": normalize(x),
        "gloss": Sparse(np.asarray((0, len(ids)), "i"), ids, v),
    }


def fields(op, q, ids):
    rec = op.record
    x, idx = rec.ops.gather(rec.doc, rec.ptr, np.ascontiguousarray(ids, "i"))
    return op.kernel.measure(query(q) @ x.T, idx)


def observed(raw, z):
    which, basis = focus(z)
    return extension("river").local(raw, which.astype("i"), np.ascontiguousarray(basis))


def direct(t, columns):
    return coefficient(t, np.ascontiguousarray(columns.T, dtype="f"))


def fast(t, columns):
    return t.read(np.ascontiguousarray(columns, dtype="f"))


class Reader:
    def __init__(self, early, host, scale, tables, trees, native):
        self.early = early
        self.host = host
        self.scale = scale
        self.tables = tables
        self.trees = trees
        self.native = native

    def reply(self, s, param):
        if not isinstance(param, (Plan, str)):
            return self.early.reply(s, param)
        start = perf_counter_ns()
        old = param in (SIMPLE, REPLICATE)
        q = encode(self.tables, s, old)
        ready = perf_counter_ns()
        if param in QUICK:
            kind, limit = param.split("_")
            size = int(limit)
        else:
            kind, size = "pairs", M
        panel = self.host.request([s], q, True).panel("combined", kind, size)
        ids = panel.ids[0]
        matrix = np.ascontiguousarray(panel.features(kind), dtype="f")
        depth = positions = 0
        acquired = None
        if param in QUICK:
            y = fast(self.native[kind], matrix)
        elif old:
            if param == SIMPLE:
                y = direct(self.trees["refit"], matrix)
            else:
                mode = "faces"
                acquired = np.arange(size)
        elif param in LAYERS:
            mode = param.split("_")[0]
            acquired = np.arange(size)
        elif isinstance(param, Plan):
            if param != LOCAL:
                y = fast(self.native["refit"], matrix)
            if param != STATIC:
                mode = "faces"
                acquired = (
                    np.arange(size)
                    if param == LOCAL
                    else acquire(param, y, ids, self.early.book.length[ids], self.scale)
                )
        else:
            raise ValueError("Unsupported method")
        ranked = perf_counter_ns()
        if acquired is not None and len(acquired):
            z = self.early.tokenize.single(s)
            ask = self.early.ask[mode](z)[0]
            chosen = ids[acquired]
            raw = fields(self.early.prepared[mode], ask, chosen)
            if param in LAYERS or old:
                layer = "relative" if not old else "local"
                extra = summarize(z[0], raw).layer(layer).T
            else:
                layer = "local"
                extra = observed(raw, z[0])
            design = np.vstack((matrix[:, acquired], extra))
            key = mode + "_" + layer
            if old:
                update = direct(self.trees[key], design)
            else:
                update = fast(self.native[key], design)
            if len(acquired) == size:
                y = update
            else:
                y[acquired] = update
            depth = len(acquired)
            positions = int(self.early.book.length[chosen].sum())
        result = ranking(ids, y)
        final = perf_counter_ns()
        out = tuple(map(int, result))
        docs = tuple(self.early.book.raw[i].encode("utf-8") for i in out)
        finish = perf_counter_ns()
        timing = (finish - start, ready - start, ranked - ready, final - ranked, finish - final)
        charges = depth, positions, size, sum(map(len, docs))
        return Reply(out, docs, timing, charges)
