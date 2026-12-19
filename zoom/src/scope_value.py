"""Plain-question response probes. No labels or question ownership in the blind readers."""

import csv
import io

import numpy as np

from .scope_pair import CONTROL, HOME, OUT, PRIMARY, TIMES, check
from .scope_pair_compact import READERS, choose, compact, local, statistics
from .scope_pair_teacher import Output, blind, literal, separated

BASE = HOME / "values"
DERIVATIVE = PRIMARY + "@direct"
ORDINARY = CONTROL + "@direct"
GRIDS = tuple(PRIMARY + "@" + k for k in ("draw2", "draw33", "draw65537", "grid33"))
STORED = (ORDINARY, DERIVATIVE, *GRIDS, "direct256@direct", "field256@direct", "split256@direct")
FUNCS = ("exact", "exchange", "local", "passage", "uniform", "uniform_passage", "query", *STORED)
WEIGHTS = {"exchange": "exact", **{k: DERIVATIVE for k in GRIDS}}
PRIMARY_TESTS = ("exact", "passage", "local")
SEED = 681399
NULLS = 9999
TOLERANCE = 1.0e-10


def rows(tag):
    with (OUT / f"scope_value_{tag}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(tag, data, mode):
    check(mode in ("export", "verify", "replay") and data)
    check(all(list(z) == list(data[0]) for z in data))
    stream = io.StringIO()
    w = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    path = OUT / f"scope_value_{tag}.csv"
    if mode == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(stream.getvalue().encode())
    if mode != "replay":
        check(path.read_bytes() == stream.getvalue().encode(), path)
    else:
        for i, (before, after) in enumerate(
            zip(rows(tag), csv.DictReader(io.StringIO(stream.getvalue())), strict=True)
        ):
            check(list(before) == list(after))
            for k, x in before.items():
                y = after[k]
                if x != y:
                    check(not (x.lstrip("-").isdigit() and y.lstrip("-").isdigit()), tag, k, i)
                    check(np.isclose(float(x), float(y), atol=2e-8, rtol=3e-9), tag, k, i)


def filename(h):
    return BASE / f"responses-{h:02d}.npy"


def local_read(q, docs, where, ptr, other):
    """Two accumulated readings of the literal marked passage alone."""
    n, d = q.shape
    check(ptr[0] == 0 and ptr[-1] == n and len(ptr) == len(where) + 1)
    result = Output.allocate(2, n, n, d)
    for i, slot in enumerate(where):
        sl = slice(*ptr[i : i + 2])
        for j, doc in enumerate(docs):
            block = slice(*doc.ptr[slot : slot + 2])
            k, v = doc.k[block], doc.v[block]
            if not other:
                dot = q[sl] @ k.T / np.sqrt(d)
                for u, t in enumerate(TIMES):
                    s = t * dot
                    m = s.max(axis=1)
                    y = np.exp(s - m[:, None])
                    result.z[u, j, sl] = m + np.log(y.mean(1))
                    result.y[u, j, sl] = (y @ v) / y.sum(1)[:, None]
            else:
                dot = k @ q[sl].T * (1 / np.sqrt(d))
                for u, t in enumerate(TIMES):
                    s = t * dot
                    m = s.max(axis=0)
                    y = np.exp(s - m)
                    total = y.sum(0)
                    result.z[u, j, sl] = m + np.log(total) - np.log(len(k))
                    result.y[u, j, sl] = ((v.T @ y) / total).T
    return result.verify()


def exchange(full, part, sizes, counts):
    """Replace the old local contribution, keeping the previous total as the unit."""
    check(full.y.shape == part.y.shape and part.z.shape == full.z.shape == part.y.shape[:-1])
    check(sizes.shape == (2,) and counts.shape == full.z.shape[1:])
    check(((0 < counts) & (counts < sizes[:, None])).all())
    old = counts * np.exp(part.z - full.z) / sizes[:, None]
    added = counts[::-1] * np.exp(part.z[:, ::-1] - full.z) / sizes[:, None]
    ratio = 1 - old + added
    check((old >= 0).all() and (old <= 1 + 1e-10).all() and (ratio > 1.0e-8).all())
    switched = (full.y - old[..., None] * part.y + added[..., None] * part.y[:, ::-1]) / ratio[
        ..., None
    ]
    expected = sizes[:, None] - counts + counts[::-1]
    mass = full.z + np.log(ratio) + np.log(sizes[:, None] / expected)
    result = Output(
        np.concatenate((full.y, switched), axis=1), np.concatenate((full.z, mass), axis=1)
    )
    return result.verify(), float(old.max()), float(ratio.min())


def pooled(values, ptr, other=False):
    """Question x edition, retaining all components of each head."""
    check(values.shape[1] == 2 and values.shape[2] == ptr[-1])
    if other:
        return np.stack(
            [values[:, :, a:b].mean(axis=2) for a, b in zip(ptr, ptr[1:], strict=False)], axis=1
        )
    numerator = np.add.reduceat(values, ptr[:-1], axis=2).transpose(0, 2, 1, 3)
    return numerator / np.diff(ptr)[None, :, None, None]


def controls(q, docs, where, ptr, other):
    out = []
    for doc in docs:
        if other:
            y = np.stack([doc.v[slice(*doc.ptr[i : i + 2])].mean(0) for i in where])
        else:
            y = np.add.reduceat(doc.v, doc.ptr[:-1], axis=0) / np.diff(doc.ptr)[:, None]
            y = y[where]
        out.append(y)
    average = np.stack([d.v.mean(0) for d in docs])
    supplied = np.stack(out, axis=1)
    uniform = np.broadcast_to(average, supplied.shape)
    m = np.broadcast_to(q[None, None], (2, 2, *q.shape))
    return dict(
        uniform=np.stack((uniform, uniform)),
        uniform_passage=np.stack((supplied, supplied)),
        query=pooled(m, ptr, other),
    )


def build(q, layout, docs, where, store, bank, other=False, old=None):
    """The actual compact evaluations receive no source positions. Only the diagnostic gets them."""
    n = layout.plain
    ptr = layout.positions[: layout.n + 1]
    check(q.shape == (n, 32) and where.shape == (layout.n,))
    slots = np.repeat(where, np.diff(ptr))
    sizes = np.array(list(map(len, docs)))
    passage = local_read(q, docs, where, ptr, other)
    counts = np.stack([np.diff(doc.ptr)[slots] for doc in docs])
    if other:
        four = separated(q, n, docs, slots, block=48)
        meta = {}
    else:
        full = blind(q, n, docs, block=64)
        four, share, margin = exchange(full, passage, sizes, counts)
        meta = dict(largest_local_weight=share, min_new_ratio=margin)
        del full
    locations = np.unique(np.r_[0, n - 1, np.linspace(0, n - 1, 17).round().astype(int)])
    meta.update(literal(q, slots, docs, four, n, locations))
    full = choose(four)
    focal = local(four)
    err = 0.0
    miss = 0.0

    def audit(key, x, direct):
        nonlocal err, miss
        if old is None:
            return
        i = READERS.index(key)
        stats = statistics(layout, full, focal, x, direct)
        means = np.add.reduceat(x.z, ptr[:-1], axis=2) / np.diff(ptr)
        prev = old["stats"][i]
        err = max(err, float(np.max(abs(stats - prev) / (1 + abs(prev)))))
        miss = max(miss, float(np.max(abs(means - old["forecasts"][i, :, :, :, 0]))))
        check(max(err, miss) < 1e-8, key, err, miss)

    audit("exact", full, full)
    audit("isolated", focal, full)
    audit("a_only", choose(four, 0, 2), full)
    audit("b_only", choose(four, 3, 1), full)
    data = dict(
        exact=pooled(full.y, ptr, other),
        exchange=pooled(four.y[:, 2:], ptr, other),
        local=pooled(focal.y, ptr, other),
        passage=pooled(passage.y, ptr, other),
        **controls(q, docs, where, ptr, other),
    )
    del passage, four
    direct = None
    for name in STORED:
        writer, reader = name.split("@")
        tab = bank[reader] if reader != "direct" else None
        pred = compact(q, n, store[writer], sizes, tab, 125 if other else 256, other)
        if tab is None:
            direct = pred
        else:
            check(writer == PRIMARY and direct is not None)
        audit(name, pred, direct)
        data[name] = pooled(pred.y, ptr, other)
    check(tuple(data) == FUNCS)
    values = np.stack(list(data.values()))
    check(values.shape == (len(FUNCS), 2, layout.n, 2, 32) and np.isfinite(values).all())
    check(np.max(abs(values[2] - (values[0] + values[1, :, :, ::-1]) * 0.5)) < 1e-10)
    check(np.array_equal(values[6, :, :, 0], values[6, :, :, 1]))
    check(np.all(values[4] == values[4, :, :1]))
    meta.update(
        rows=n,
        products=int(n * sizes.sum()),
        compact_per_method=int(n * 512),
        supplied_products=int(counts.sum()),
        relative_energy_gap=err,
        mean_mass_gap=miss,
    )
    return values, meta
