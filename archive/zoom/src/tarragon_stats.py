"""Reselect direct competitors inside each paired title draw, including independent displays."""

import numpy as np

from . import tarragon_place as stage
from .caraway_stats import DRAWS, SEED, ci, cluster_boot, group_ids, ordered
from .ginger_read import MODES
from .guten import WIDTHS, check
from .tarragon_labels import (
    BASE,
    BLOCK,
    DIRECT,
    EXTRA,
    KEEP,
    LIMIT,
    LOCAL,
    NAMES,
    PREFIX,
    PRIMARY,
    WIDE,
)

PANELS = {
    "val": ("val",),
    "eval": ("eval", "familiar", "other"),
    "english": ("all", "clear", "other"),
}
SIZES = {"val": (887, 851), "eval": (7830, 6930), "english": (1031, 929)}


def pack(stream, part):
    d = dict(names=np.asarray(NAMES))
    keys = PANELS[part]
    titles = []
    flags = []
    rows = []
    for j, (label, flag, count, metrics) in enumerate(stream):
        if j == 0:
            names = tuple(metrics)
            d["fields"] = np.array(names)
        check(tuple(metrics) == names)
        y = np.stack([metrics[k] for k in names])
        check(y.shape == (len(names), len(NAMES), 3))
        v = metrics["text"]
        check(((v == 0) | (v == 1)).all())
        row = np.r_[count, v.ravel()].astype("i1")
        titles.append(label)
        flags.append(flag)
        rows.append(row)
        for k in keys if len(keys) == 1 else (keys[0], keys[1] if flag else keys[2]):
            if k + "_sum" not in d:
                d[k + "_sum"] = np.zeros_like(y, "d")
            d[k + "_sum"] += y
        if (j + 1) % 500 == 0:
            print(part, j + 1, flush=True)
    check((len(rows), len(set(titles))) == SIZES[part])
    flags = np.array(flags, bool)
    titles = np.array(titles)
    rows = np.stack(rows)
    for k, use in zip(keys, (np.ones(len(rows), bool), flags, ~flags), strict=False):
        idx = group_ids(titles[use])
        x = np.zeros((int(idx.max()) + 1, rows.shape[1]), "i2")
        np.add.at(x, idx, rows[use])
        by = ordered(x)
        check((by >= 0).all() and np.array_equal(by.sum(0), rows[use].sum(0)))
        d[k + "_counts"] = by
    if len(keys) == 3:
        check(
            np.allclose(
                d[keys[0] + "_sum"],
                d[keys[1] + "_sum"] + d[keys[2] + "_sum"],
                atol=1.0e-7,
                rtol=0.0,
            )
        )
    return d


def restore(d, k):
    check(tuple(d["names"]) == NAMES)
    m = dict(zip(d["fields"].tolist(), d[k + "_sum"], strict=True))
    x = d[k + "_counts"]
    n = x[:, 0]
    totals = dict(zip(BASE, x[:, :4].sum(0).tolist(), strict=True))
    y = x[:, 4:].reshape(len(n), len(NAMES), 3)
    check(
        (n >= 1).all()
        and (y >= 0).all()
        and (y <= x[:, 1, None, None]).all()
        and np.array_equal(y.sum(0), m["text"])
    )
    return n, y, totals, m


def select(d):
    _, _, _, m = restore(d, "val")
    out = {"fixed": PRIMARY}
    for i, mode in enumerate(MODES):
        pool = i * BLOCK + PREFIX + np.flatnonzero(stage.CANDIDATE)
        out[mode] = int(pool[m["text"][pool].sum(1).argmax()])
    return out


def describe(d, k):
    n, _, data, m = restore(d, k)
    out = []
    for i, label in enumerate(NAMES):
        mode = MODES[i // BLOCK]
        for j, w in enumerate(WIDTHS):
            stats = {t: float(row[i, j]) for t, row in m.items()}
            out.append(
                dict(
                    part=k,
                    name=label,
                    reader=mode,
                    width=w,
                    primary=int(i == PRIMARY),
                    direct=int(DIRECT[i]),
                    nested=int(KEEP[i]),
                    wide=int(WIDE[i]),
                    three=int(LIMIT[i]),
                    new=int(EXTRA[i]),
                    titles=len(n),
                    **data,
                    **stats,
                    coverage=100 * stats["text"] / n.sum(),
                    f1=200 * stats["correct"] / max(1, data["short_gold"] + stats["given"]),
                    source_f1=200 * stats["located"] / max(1, data["long_gold"] + stats["offered"]),
                    average=stats["words"] / n.sum(),
                    excerpts=stats["runs"] / n.sum(),
                )
            )
    return out


def menus(h):
    index = np.arange(len(NAMES))
    reader = h // BLOCK
    same = index // BLOCK == reader
    direct = LIMIT & DIRECT
    alternative = (index != h) & LIMIT
    choices = dict(
        direct=direct,
        matched=direct & KEEP & WIDE,
        nested=direct & KEEP,
        previous=direct & ~EXTRA,
        current=direct & EXTRA,
        same_reader=direct & same,
        wide=direct & WIDE,
        all=alternative,
        all_matched=alternative & KEEP & WIDE,
        six_direct=DIRECT,
        six_all=index != h,
    )
    selected = {k: np.flatnonzero(v) for k, v in choices.items()}
    row = h % BLOCK - PREFIX
    case, planner = stage.OPTIONS[row]
    check(not case.direct and planner != "free")
    name = LOCAL[h % BLOCK]

    def peer(t):
        return [reader * BLOCK + LOCAL.index(t)]

    selected.update(
        one=[reader * BLOCK + PREFIX + int(stage.PAIR[row])],
        other_reader=[(1 - reader) * BLOCK + h % BLOCK],
    )
    if h == PRIMARY:
        for alt in ("forward", "back", "free"):
            selected[alt] = peer(name.removesuffix("joint") + alt)
        for cap in ("24", "384"):
            selected["cap_" + cap] = peer(name.replace("128", cap))
        selected["unpin"] = peer(name.replace("_joint", "_nopin_joint"))
        selected["temperature"] = peer(name.replace("full", "warm"))
        selected["crop"] = peer(name.replace("solve_unit", "crop"))
    return selected


def paired(d, k, decision, draws=DRAWS):
    n, x, _, _ = restore(d, k)
    point = 100 * x.sum(0) / n.sum()
    # Restrict the large frequency multiply to distinct outcome columns.
    source = x.reshape(len(n), -1)
    columns = {}
    positions = []
    ix = []
    for i, col in enumerate(source.T):
        key = col.tobytes()
        if key not in columns:
            positions.append(i)
            columns[key] = len(positions) - 1
        ix.append(columns[key])
    ix = np.asarray(ix).reshape(len(NAMES), 3)
    del columns
    trial = cluster_boot(source[:, positions], n, draws=draws)
    trial *= 100
    out = []
    envelope = {}
    for design, h in decision.items():
        candidate = trial[:, ix[h]]
        for tag, group in menus(h).items():
            opt = np.asarray(group, "i")
            key = tuple(opt)
            if key not in envelope:
                best = np.zeros((draws, 3))
                top = np.zeros(draws)
                for low in range(0, len(opt), 32):
                    y = trial[:, ix[opt[low : low + 32]]]
                    best = np.maximum(best, y.max(1))
                    top = np.maximum(top, y.mean(2).max(1))
                envelope[key] = (best, top)
            best, top = envelope[key]
            leader = opt[point[opt].argmax(0)]
            one = opt[point[opt].mean(1).argmax()]
            for j, label in enumerate((*map(str, WIDTHS), "mean", "fixed")):
                if j < 3:
                    ref = leader[j]
                    mine, rival, who = point[h, j], point[ref, j], NAMES[ref]
                    gains = candidate[:, j] - best[:, j]
                elif j == 3:
                    mine, rival, who = point[h].mean(), point[opt].max(0).mean(), "per_width"
                    gains = (candidate - best).mean(1)
                else:
                    mine, rival, who = point[h].mean(), point[one].mean(), NAMES[one]
                    gains = candidate.mean(1) - top
                out.append(
                    dict(
                        part=k,
                        design=design,
                        name=NAMES[h],
                        width=label,
                        against=tag,
                        leader=who,
                        n=int(n.sum()),
                        titles=len(n),
                        controls=len(opt),
                        patterns=len(positions),
                        mine=mine,
                        rival=rival,
                        delta=mine - rival,
                        **ci(gains, 3),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return out
