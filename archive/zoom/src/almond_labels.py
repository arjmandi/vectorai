"""Training annotations read after capture. No source or position is ever inserted."""

import numpy as np
import orjson

from .almond_inputs import paths
from .caraway import decode
from .caraway_labels import Truth
from .guten import check
from .tulip import digest, save


def labels(x, source):
    ptr = x["ptr"]
    tags, full, spans = [], [], []
    for i, raw in zip(range(len(ptr) - 1), source, strict=True):
        ident, cs, words, g = raw
        answer = Truth.make({"id": ident, "candidates": cs}, g, "fit").marks[0]
        runs = answer.short if isinstance(answer.short, tuple) else ()
        polar = answer.short if isinstance(answer.short, int) else -1
        tags.append((answer.idx, polar, len(runs)))
        ids = np.asarray(words, "i")
        visible = ids.searchsorted(np.asarray(runs, "i").reshape(-1, 2))
        for t in range(ptr[i], ptr[i + 1]):
            slot, a, b, offset = x["crop"][t]
            w = x["length"][x["words"][t] : x["words"][t + 1]]
            bounds = offset + np.cumsum(np.r_[0, w], dtype="i")
            check(b <= len(ids) and bounds[-1] == x["parts"][t + 1] - x["parts"][t] - 1)
            count = 0
            for j, (u, v) in enumerate(visible):
                if a <= u < v <= b and w[u - a] and w[v - a - 1]:
                    lo, hi = bounds[u - a], bounds[v - a] - 1
                    check(offset <= lo <= hi < bounds[-1])
                    spans.append((t, j, lo, hi))
                    count += 1
            full.append(
                (int(x["selected"][i, slot] == answer.idx), count, int(count == len(runs) > 0))
            )
    return dict(
        tag=np.array(tags, "i").reshape(-1, 3),
        flag=np.array(full, "i").reshape(-1, 3),
        span=np.array(spans, "i").reshape(-1, 4),
    )


def emit(x, d, raw_marks):
    f, g, _ = paths(d["shard"])
    check(digest(f) == d["input"])
    with raw_marks.open("rb") as source:
        target = labels(x, (orjson.loads(v) for v in decode(source)))
    h = save(g, target)
    return target, h


def count(x, y):
    idx, polar, arity = y["tag"].T
    have, hits, ok = y["flag"].T
    source = idx >= 0
    check((arity >= 0).all() and (hits >= 0).all() and hits.sum() == len(y["span"]))
    check(len(hits) == len(x["crop"]) and len(idx) == len(x["id"]))
    grp = np.repeat(np.arange(len(idx)), np.diff(x["ptr"]))
    slots = x["crop"][:, 0]
    check((ok == ((hits == arity[grp]) & (hits > 0))).all())
    check((have == (x["selected"][grp, slots] == idx[grp])).all())
    check((hits <= arity[grp]).all())
    rows = []
    for hold, name in enumerate(("train", "check")):
        take = x["hold"] == hold
        view = take[grp]
        out = dict(
            group=name,
            n=int(take.sum()),
            empty=int((take & (np.diff(x["ptr"]) == 0)).sum()),
            shared=int((take & x["shared"]).sum()),
            source=int((take & source).sum()),
            polar=int((take & (polar >= 0)).sum()),
            none=int((take & (polar < 0) & (arity == 0)).sum()),
            single=int((take & (arity == 1)).sum()),
            multi=int((take & (arity > 1)).sum()),
            crops=int(view.sum()),
            pieces=int(np.diff(x["parts"])[view].sum()),
        )
        check(sum(out[t] for t in ("polar", "none", "single", "multi")) == out["n"])
        for k in (1, 4, 16):
            use = (slots < k) & view
            for tag, passed in (
                ("source", have > 0),
                ("any", hits > 0),
                ("complete", ok > 0),
                ("single", (ok > 0) & (arity[grp] == 1)),
                ("joint", (ok > 0) & (have > 0)),
            ):
                out[tag + str(k)] = int(len(np.unique(grp[use & passed])))
        rows.append(out)
    return rows
