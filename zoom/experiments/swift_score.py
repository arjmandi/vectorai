"""Re-score the union of new nominations, sharing only identical (question, passage) pairs."""

import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.library_search import order, take

from .coincidence_fit import assets, read
from .common import write
from .dictionary_parity import load
from .race_data import HOME, encode, tokenizer
from .race_model import model, predict
from .race_scores import path
from .volume_data import full, titles

KEYS = ("direct", "pairs")
SPEC = "survival-2"


def file(j):
    return HOME / f"swift-{j}.npz"


class Index:
    def __init__(self, keys=KEYS):
        self.tables = {k: load(k) for k in ("sse", "shimmer")}
        self.models = {k: read("combined_" + k) for k in keys}

    def query(self, host, qs):
        q = {
            "sse": self.tables["sse"].encode(qs, True),
            "gloss": self.tables["shimmer"].encode(qs, True),
        }
        panel = host.request(qs, q, True).panel(
            "combined", "pairs" if "pairs" in self.models else "direct"
        )
        return panel.ids, {k: panel.rank(k, m) for k, m in self.models.items()}


def union(ids, prior, old):
    """Build outputs and a map from missing records to the shared query of the reader."""
    out, unique, ordinal, known = {}, [], {}, {}
    for i, row in enumerate(old["ids"]):
        for j, p in enumerate(row):
            known[i, int(p)] = (old["values"][i, j], old["tokens"][i, j])
    for key in KEYS:
        a = prior[key]
        sel = order(a, 96)
        docs = take(ids, sel)
        assert np.all(np.diff(np.sort(docs), axis=1) > 0) and np.isfinite(a).all()
        lookup = np.full(docs.shape, -1, "i")
        y = np.zeros_like(docs, dtype="f")
        t = np.zeros_like(docs, dtype="i")
        for (i, u), p in np.ndenumerate(docs):
            pos = (i, int(p))
            if pos in known:
                y[i, u], t[i, u] = known[pos]
            else:
                if pos not in ordinal:
                    ordinal[pos] = len(unique)
                    unique.append(pos)
                lookup[i, u] = ordinal[pos]
        out[key] = (sel, y, t, lookup)
    return out, unique, known


def apply(index, t, net, j, smoke=False):
    a = clock()
    x = full(j)
    qs = x["questions"][:2] if smoke else x["questions"]
    ids, prior = index.query(assets(j, ["combined"]), qs)
    with np.load(path(SPEC, j)) as f:
        out, fresh, known = union(
            ids, prior, {k: f[k][: len(qs)] for k in ("ids", "values", "tokens")}
        )
    b = clock()
    parity = list(known)[:: max(1, len(known) // 24)][:24]
    pair = [(qs[i], x["docs"][p]) for i, p in parity + fresh]
    tokens = encode(t, pair)
    lengths = np.array(list(map(len, tokens)), "i")
    c = clock()
    values = predict(net, tokens)
    d = clock()
    m = len(parity)
    assert np.array_equal(lengths[:m], [known[s][1] for s in parity])
    err = float(np.max(np.abs(values[:m] - [known[s][0] for s in parity])))
    if err > 1e-4 or not np.isfinite(values).all():
        raise ValueError(f"Different reviewer {err}")
    ans = dict(ids=ids)
    stats = dict(
        book=j,
        questions=len(qs),
        parity=m,
        maximum=err,
        union_new=len(fresh),
        tokens=int(lengths[m:].sum()),
        nominate=b - a,
        prepare=c - b,
        review=d - c,
    )
    for k, (sel, y, w, g) in out.items():
        new = g >= 0
        y[new] = values[m:][g[new]]
        w[new] = lengths[m:][g[new]]
        assert (w > 0).all() and (w <= 384).all()
        stats["new_" + k] = new.sum()
        stats["tokens_" + k] = w.sum()
        ans.update({k: prior[k], k + "_sel": sel, k + "_z": y, k + "_t": w})
    if not smoke:
        dst = file(j)
        tmp = dst.with_suffix(".temporary.npz")
        np.savez(tmp, **ans)
        tmp.replace(dst)
    print(j, len(qs), len(fresh), round(b - a, 3), round(d - c, 3), round(err, 7), flush=True)
    return stats


def run(parts):
    torch.set_num_threads(2)
    index, t, net = Index(), tokenizer(), model("survival", 2)
    net.max_seq_length = 384
    for part in parts:
        if part == "smoke":
            apply(index, t, net, 16, True)
            continue
        assert part in ("val", "test")
        log = []
        for j in titles(part):
            log.append(apply(index, t, net, j))
            write("swift_score_" + part, log)


if __name__ == "__main__":
    run(sys.argv[1:])
