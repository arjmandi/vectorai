"""Reference-only checks and whole-book comparisons after choices are frozen."""

import numpy as np

from .acacia_features import overlap
from .azalea_compare import compare, weights
from .guten import WIDTHS, check
from .holly_books import HEADS, LEVELS, METHODS
from .sycamore_pair import distinct


def credit(offer, ids, hit):
    check(ids.shape == (len(METHODS), 3) and ids.dtype.kind == "i")
    check(0 <= ids.min() and ids.max() < len(offer.views) and hit.shape == (len(offer.views),))
    check(hit.dtype == np.dtype(bool))
    x = offer.shape[ids]
    check((x[..., 0] <= WIDTHS).all() and not x[..., 4].any())
    words = offer.shape[:, 0]
    table = overlap(offer.views, words).astype("i")
    lost = x[:, :-1, 0] - table[ids[:, :-1], ids[:, 1:]]
    q = hit[ids]
    check(not lost.any() and (q[:, :-1] <= q[:, 1:]).all())
    reachable = words <= WIDTHS[0]
    eligible = []
    for limit in WIDTHS:
        reachable = (words <= limit) & (reachable @ (table == words[:, None]))
        eligible.append(np.any(reachable & hit))
    check(np.all(q <= eligible))
    return dict(
        hit=q,
        choices=ids.astype("i2"),
        lost=lost.astype("i2"),
        audit=x.astype("i2"),
        feasible=np.array(eligible),
        count=np.asarray(len(hit), "i"),
    )


def verify(d):
    books = d["books"].tolist()
    n = len(books)
    check(n in (16, 60) and n == len(set(books)) and d["names"].tolist() == list(METHODS))
    dims = {
        "hit": (len(METHODS), 3),
        "choices": (len(METHODS), 3),
        "lost": (len(METHODS), 2),
        "audit": (len(METHODS), 3, 6),
        "feasible": (3,),
        "count": (),
    }
    check(set(d) == {"books", "names", *dims})
    for k, shape in dims.items():
        check(d[k].shape == (n, 30, *shape) and d[k].dtype.kind in "bi")
    a, h = d["audit"], d["hit"]
    check(np.all(a >= 0) and np.all(a[..., 0] <= WIDTHS))
    check(not a[..., 4].any() and not d["lost"].any())
    check((d["count"] >= 1).all() and (d["count"] <= 3600).all())
    check((d["choices"] >= 0).all() and (d["choices"] < d["count"][..., None, None]).all())
    check((h[..., :-1] <= h[..., 1:]).all() and (h <= d["feasible"][:, :, None, :]).all())
    check(not h[a[..., 0] == 0].any())
    return d


def summary(d):
    h, a, choice = d["hit"], d["audit"], d["choices"]
    rows = []
    for i, name in enumerate(METHODS):
        root = i - i % len(LEVELS)
        for j, w in enumerate(WIDTHS):
            x = a[:, :, i, j]
            v = h[:, :, i, j]
            direct = h[:, :, root, j]
            rows.append(
                dict(
                    method=name,
                    width=w,
                    questions=int(v.size),
                    hit=int(v.sum()),
                    ceiling=int(d["feasible"][:, :, j].sum()),
                    words=int(x[..., 0].sum()),
                    empty=int((x[..., 0] == 0).sum()),
                    guarded=int(x[..., 2].sum()),
                    partial=int(x[..., 3].sum()),
                    broken=int(x[..., 4].sum()),
                    markers=int(x[..., 5].sum()),
                    lost=int(d["lost"][:, :, i].sum()),
                    changed=int((choice[:, :, i, j] != choice[:, :, root, j]).sum()),
                    gained=int((v & ~direct).sum()),
                    missed=int((~v & direct).sum()),
                )
            )
    return rows


def paired(d, old=None):
    n = len(d["books"])
    scores = d["hit"].sum(1)
    w = weights(n)
    rows = []

    def pool(tag, index, *rivals):
        labels = []
        values = []
        for names, a in rivals:
            labels.extend(names)
            values.append(a)
        all_scores = np.concatenate(values, axis=1)
        check(
            len(labels) == len(set(labels)) == all_scores.shape[1] and METHODS[index] not in labels
        )
        keep = distinct(all_scores)
        table = compare(
            w, tag, METHODS[index], scores[:, index], [labels[j] for j in keep], all_scores[:, keep]
        )
        for r in table:
            r["distinct"] = r["methods"]
            r["methods"] = len(labels)
        rows.extend(table)

    def sub(indices):
        return [METHODS[k] for k in indices], scores[:, indices]

    identity = (["coefficient_sweep"], scores[:, 0:1])
    direct = sub(list(range(len(LEVELS), len(METHODS))))
    pool("same_law", 0, identity)
    pool("other_heads", 0, direct)
    pool("exact_other_heads", 0, sub([len(LEVELS), 2 * len(LEVELS)]))
    coarse = LEVELS.index(("lower", 224))
    for h in range(len(HEADS)):
        base = h * len(LEVELS)
        for k in range(1, len(LEVELS)):
            pool("exact_same_head", base + k, sub([base]))
    pool("coarse_vs_direct", coarse, direct, identity)
    if old is not None:
        pool("earlier", 0, old)
        pool("registered", 0, old, direct, identity)
        pool("coarse_registered", coarse, old, direct, identity)
        pool("all_other", 0, old, sub(list(range(1, len(METHODS)))), identity)
    return rows
