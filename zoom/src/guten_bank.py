"""Anonymous numerical forecasts on all observed neighborhoods. No targets or source strings."""

from time import perf_counter as clock

import numpy as np

from .guten import check
from .guten_clauses import CUTS, all_cells, describe, expand
from .guten_estimate import TARGETS, join_outputs
from .guten_features import SOURCES, feature_rows
from .guten_rank import CANDIDATES

TOP = 32
SITES = ("peak", "locus", "local_field", "left", "right", "start", "stop", "parent")
WORK = ("reader", "modern", "whole", "cross")
OBS = ("margin", "raw", "modern", "cross")
CUT = {"initial": "syntax", "read": "reply", "all": "reply", "blind": "blind", "hidden": "syntax"}


def assemble(shape, clauses, scores, limit=TOP):
    check(len(clauses.sizes) == np.prod(shape))
    p = clauses.probability(scores)
    select, groups, keep, amount = clauses.short(p, limit)
    sizes = np.minimum(limit, clauses.sizes)
    g, j = expand(sizes)
    check(np.array_equal(g, groups))
    mass = np.zeros((len(sizes), limit), "d")
    # Use the first retained interval also in zero-mass slots. These do not change any decision.
    place = np.repeat(select[np.cumsum(sizes) - sizes, None], limit, axis=1)
    place[g, j] = select
    mass[g, j] = keep
    check(np.all(np.diff(mass, axis=1) <= 1e-14) and np.allclose(mass.sum(1), 1))
    return dict(
        extent=clauses.spans[place].reshape(*shape, limit, 2),
        mass=mass.reshape(*shape, limit),
        kept=amount.reshape(shape),
        size=clauses.sizes.reshape(shape),
    )


def section(src, mode):
    return {k[len(mode) + 1 :]: v for k, v in src.items() if k.startswith(mode + "_")}


def root(bundle, data, src, count=CANDIDATES):
    x = feature_rows(data, src, count)
    values = bundle.location(src, x)
    result = {k: values[k] for k in TARGETS}
    result["anchor"] = x.anchor
    result["edges"] = x.edges
    return result


def detail(bundle, index, questions, data, cut, count=CANDIDATES):
    shape = len(questions), count
    i, j = all_cells(shape)
    t0 = clock()
    a = describe(*index, questions, data, i, j, cut)
    t = clock()
    z = bundle.extent(cut, a)
    u = clock()
    result = assemble(shape, a, z)
    t1 = clock()
    return result, dict(
        mode=cut,
        input=t - t0,
        model=u - t,
        reduce=t1 - u,
        seconds=t1 - t0,
        rows=len(a.x),
        cols=a.x.shape[1],
        mean=float(result["kept"].mean()),
        minimum=float(result["kept"].min()),
    )


def capture(bundle, index, questions, data):
    tables = {k: data[k] for k in SITES}
    for t in WORK:
        tables[t + "_work"] = data[t + "_work"]
    for k in OBS:
        tables["raw_" + k] = data["reply_" + k]
    attempts = []
    for src in SOURCES:
        t = clock()
        r = root(bundle, data, src)
        seconds = clock() - t
        attempts.append(
            dict(
                mode=src,
                input=0.0,
                model=seconds,
                reduce=0.0,
                seconds=seconds,
                rows=r["anchor"].size,
                cols=0,
                mean=1.0,
                minimum=1.0,
            )
        )
        tables.update({src + "_" + k: v for k, v in r.items()})
    for cut in CUTS:
        v, cost = detail(bundle, index, questions, data, cut)
        attempts.append(cost)
        tables.update({"shape_" + cut + "_" + k: a for k, a in v.items()})
    validate(tables, len(questions))
    return tables, attempts


def validate(z, n):
    shape = n, CANDIDATES
    check(all(np.isfinite(v).all() for v in z.values()))
    left, r = z["left"], z["right"]
    check(left.shape == r.shape == shape and ((0 <= left) & (left < r)).all())
    for k in SITES:
        check(z[k].shape == shape)
    for k in SOURCES:
        v = section(z, k)
        check(set(v) == set(TARGETS) | {"anchor", "edges"})
        check(all(v[t].shape == shape for t in (*TARGETS, "anchor")))
        check(v["edges"].shape == (*shape, 2))
    for k in CUTS:
        v = section(z, "shape_" + k)
        check(set(v) == {"mass", "extent", "kept", "size"})
        a, b = np.moveaxis(v["extent"], -1, 0)
        check(a.shape == b.shape == v["mass"].shape == (*shape, TOP))
        mid = 0.5 * (a + b - 1)
        check(((left[..., None] <= mid) & (mid < r[..., None])).all())
        check(((z["start"][..., None] <= a) & (a < b) & (b <= z["stop"][..., None])).all())
        check(
            (v["size"] >= 1).all()
            and (v["mass"] >= 0).all()
            and np.allclose(v["mass"].sum(-1), 1, rtol=0, atol=1e-11)
        )
        check((v["kept"] > 0).all() and (v["kept"] <= 1 + 1e-11).all())
    expected = set(SITES) | {k + "_work" for k in WORK} | {"raw_" + k for k in OBS}
    expected |= {k + "_" + t for k in SOURCES for t in (*TARGETS, "anchor", "edges")}
    expected |= {"shape_" + k + "_" + t for k in CUTS for t in ("mass", "extent", "kept", "size")}
    check(set(z) == expected)
    for k in WORK:
        x = z[k + "_work"]
        check(x.shape == (n, 20 if k == "whole" else CANDIDATES, 2) and (x > 0).all())


def restrict(z, src, count=CANDIDATES):
    """The solver receives no other signals. Unseen candidates have no numerical responses here."""
    check(1 <= count <= CANDIDATES and (src == "read" or count == CANDIDATES))
    x = {k: z[src + "_" + k][:, :count] for k in (*TARGETS, "anchor", "edges")}
    x.update(join_outputs({k: x[k] for k in TARGETS}))
    for k in ("mass", "extent", "kept", "size"):
        x[k] = z["shape_" + CUT[src] + "_" + k][:, :count]
    for k in ("left", "right", "parent", "start", "stop"):
        x[k] = z[k][:, :count]
    if src != "blind":
        x.update({k: z[k][:, :count] for k in ("peak", "locus", "local_field")})
    if src != "initial":
        for k in ("margin", "raw"):
            x["raw_" + k] = z["raw_" + k][:, :count]
    if src in ("all", "blind", "hidden"):
        for k in ("cross", "modern"):
            x["raw_" + k] = z["raw_" + k][:, :count]
    return x
