"""Independent outcome checks on frozen displays and integer correction receipts."""

import numpy as np

from .acacia_decision import LAST, MAIN, TRACE, forecast_names, names, source
from .acacia_features import PANEL, overlap
from .acacia_flow import Q
from .guten import WIDTHS, check


def stable(margins, gaps):
    """Integer comparison, including the case where a path has no alternative."""
    check(margins.shape == (*gaps.shape, 4))
    check((margins >= -1).all() and (gaps >= 0).all())
    a = margins.reshape(-1, 4)
    return np.array(
        [
            [u < 0 or int(u) ** 2 > c * int(s) for c, u in zip((2, 2, 2, 18), v, strict=True)]
            for s, v in zip(gaps.ravel(), a, strict=True)
        ],
        bool,
    ).reshape(margins.shape)


def score(p, hit, base, low):
    check(
        p.ndim == 2
        and hit.shape == (len(p),)
        and len(p) <= 3600
        and base.shape == low.shape == (p.shape[1],)
        and 0 <= p.min() <= p.max() <= Q
        and p.dtype.kind == "i"
        and hit.dtype == np.dtype(bool)
    )
    d = p.astype("i8") - Q * hit[:, None].astype("i8")
    cost = (d * d).sum(0)
    check(((cost[base] - cost) >= low).all())
    return cost


def grade(r, v, hit, pick):
    base = source(pick)
    cost = score(v["values"], hit, base, v["lower"])
    idx = v["choices"].reshape(-1, 3)
    check(0 <= idx.min() <= idx.max() < len(r.views))
    z = r.shape[idx]
    check((z[..., 0] <= WIDTHS).all() and not z[..., 4].any())
    words = r.shape[:, 0]
    matches = overlap(r.views, words).astype("i")
    lost = z[:, :-1, 0] - matches[idx[:, :-1], idx[:, 1:]]
    nested = np.arange(len(idx)) % 3 != 0
    check((lost >= 0).all() and not lost[nested].any())
    hits = hit[idx]
    check(np.all(hits[nested, :-1] <= hits[nested, 1:]))
    # Oracle for diagnosis only. A 48-word set may be reused at the next width.
    allowed = words[None, :] <= np.array(WIDTHS)[:, None]
    middle = allowed[1] & (allowed[0] @ (matches == words[:, None]))
    large = allowed[2] & (middle @ (matches == words[:, None]))
    reachable = np.stack((allowed[0], middle, large))
    upper = np.any(allowed & hit, 1)
    possible = np.any(reachable & hit, 1)
    check(np.all(hits <= upper) and np.all(hits[nested] <= possible))
    check(np.all(possible[:-1] <= possible[1:]) and np.all(possible <= upper))
    return dict(
        counts=np.array([len(hit), hit.sum(), len(r.outcome.bits)], "i"),
        available=upper,
        possible=possible,
        loss=cost,
        changed=(v["values"] != v["values"][:, base]).sum(0).astype("i2"),
        **{k: v[k] for k in ("lower", "upper", "work", "margins")},
        choices=idx.astype("i2"),
        hit=hits,
        lost=lost.astype("i2"),
        audit=z.astype("i2"),
    )


def pack(items):
    return {k: np.stack([r[k] for r in items]) for k in items[0]}


def inspect(d, part):
    n = {"val": 16, "test": 60}[part]
    books = d["books"].tolist()
    check(len(books) == len(set(books)) == n)
    pick = int(d["pick"])
    labels = forecast_names(pick)
    methods = names(pick)
    check(tuple(d["labels"]) == labels and tuple(d["methods"]) == methods)
    check(MAIN in methods and LAST in labels and len(PANEL) == 12)
    shapes = dict(
        counts=(3,),
        available=(3,),
        possible=(3,),
        loss=(31,),
        changed=(31,),
        lower=(31,),
        upper=(31,),
        work=(31, 3),
        margins=(31, 4),
        choices=(93, 3),
        hit=(93, 3),
        lost=(93, 2),
        audit=(93, 3, 6),
    )
    check(set(d) == {*shapes, "pick", "books", "labels", "methods"})
    for k, shape in shapes.items():
        check(d[k].shape == (n, 30, *shape) and d[k].dtype.kind in "bi")
    size, hits, patterns = d["counts"].transpose(2, 0, 1)
    check((size >= 1).all() and (size <= 3600).all() and (patterns >= 1).all())
    check((hits >= 0).all() and (hits <= size).all())
    check((d["available"][..., 2] == (hits > 0)).all())
    check(np.all(d["possible"] <= d["available"]))
    check((d["loss"] >= 0).all() and (d["loss"] <= size[..., None].astype("i8") * Q**2).all())
    check((d["lower"] <= d["upper"]).all())
    check((np.delete(d["lower"], labels.index("mixture"), axis=-1) >= 0).all())
    check((d["loss"][..., source(pick)] - d["loss"] >= d["lower"]).all())
    check((d["changed"] >= 0).all() and (d["changed"] <= size[..., None]).all())
    stages = [labels.index(k) for k in TRACE]
    check((np.diff(d["lower"][..., stages], axis=-1) >= 0).all())
    check((np.diff(d["upper"][..., stages], axis=-1) <= 0).all())
    nested = np.arange(93) % 3 != 0
    check(np.all(d["hit"] <= d["available"][:, :, None, :]))
    check(np.all(d["hit"][:, :, nested] <= d["possible"][:, :, None, :]))
    check((d["lost"] >= 0).all() and not d["lost"][:, :, nested].any())
    check((d["choices"] >= 0).all() and (d["choices"] < size[..., None, None]).all())
    check((d["audit"] >= 0).all() and not d["audit"][..., 4].any())
    check((d["audit"][..., 0] <= WIDTHS).all())
    return d
