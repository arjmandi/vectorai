"""Paired title counts for exact named quotations and the original answer metric."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .guten import check
from .lupine_grade import BASE, DIRECT, FAMILY, GRADE, HEAD, HISTORICAL, MAIN, MODES, RAW, TAGS
from .saffron_stats import rows
from .tarragon_stats import PANELS

PRE = len(HISTORICAL)
ABOUT = HISTORICAL + tuple(t + "_" + u for t in MODES[:2] for u in TAGS)
NAMES = HISTORICAL + tuple(t + "_" + u for t in MODES for u in FAMILY)
WIDTH = len(HEAD) + len(ABOUT) * len(RAW)


def pack(part, d, raw, answers):
    flags = d["flags"]
    n = len(flags)
    units = np.concatenate([d["past_raw"], *raw], axis=1)
    final = np.concatenate([d["past"], *answers], axis=1)
    check(units.shape == (n, len(ABOUT), len(RAW)) and final.shape == (n, len(NAMES), len(GRADE)))
    check(
        (units[:, :, 2:] <= units[:, :, :1]).all()
        and (units[:, :, 1] <= d["head"][:, 4, None]).all()
    )
    check(
        (final[:, :, 1:] <= final[:, :, :-1]).all()
        and (final[:, :, 1] <= d["head"][:, 2, None]).all()
    )
    whole = np.column_stack([d["head"], units.reshape(n, -1), final.reshape(n, -1)]).astype("i1")
    out = dict(answers=np.array(NAMES), pointers=np.array(ABOUT))
    for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
        a = aggregate(group_ids(d["groups"][j]), whole[j])
        check((a >= 0).all() and (a <= a[:, :1]).all() and a.max() < 32768)
        out[k] = ordered(a.astype("i2"))
    return out


def unpack(y):
    n = len(y)
    return (
        y[:, : len(HEAD)],
        y[:, len(HEAD) : WIDTH].reshape(n, len(ABOUT), len(RAW)),
        y[:, WIDTH:].reshape(n, len(NAMES), len(GRADE)),
    )


def summary(k, data):
    head, x, y = unpack(data)
    common = dict(part=k, titles=len(data), **dict(zip(HEAD, map(int, head.sum(0)), strict=True)))
    a = [
        dict(**common, method=t, **dict(zip(RAW, map(int, z), strict=True)))
        for t, z in zip(ABOUT, x.sum(0), strict=True)
    ]
    b = []
    for name, (m, r, u) in zip(NAMES, y.sum(0), strict=True):
        b.append(
            dict(
                **common,
                method=name,
                issued=int(m),
                correct=int(r),
                multi_right=int(u),
                f1=float(200 * r / max(1, m + common["short"])),
                precision=float(100 * r / max(1, m)),
                recall=float(100 * r / max(1, common["short"])),
            )
        )
    return a, b


def sets(names):
    def group(*begins):
        z = [i for i, t in enumerate(names) if i >= PRE and t.startswith(begins)]
        check(len(z) > 0)
        return z

    early = np.flatnonzero(DIRECT).tolist()
    new = [i for i, t in enumerate(names) if i >= PRE and "_revised_" not in t]
    d = dict(
        previous=early,
        earlier_all=list(range(PRE)),
        address_half=[BASE],
        fixed=group("initial_fixed_"),
        independent=group("initial_independent"),
        direct=group("initial_direct_"),
        single=group("initial_single_"),
        new_direct=new,
        combined=early + new,
        full=list(range(PRE)) + new,
    )
    check(len(early) == 210 and len(names) == len(set(names)))
    return d


def joins(names):
    return {t: i for i, t in enumerate(names) if i >= PRE and "_revised_" in t}


def paired(k, n, values, sim, names, keys, sub, metric, draws):
    out = []
    for tag, group in sub.items():
        w = group[int(values[group].argmax())]
        env = sim[:, group].max(1)
        for key, i in keys.items():
            check(i not in group)
            u = sim[:, i] - env
            out.append(
                dict(
                    part=k,
                    metric=metric,
                    design=key,
                    against=tag,
                    leader=names[w],
                    n=int(n.sum()),
                    titles=len(n),
                    controls=len(group),
                    mine=float(values[i]),
                    rival=float(values[w]),
                    delta=float(values[i] - values[w]),
                    **ci(u, 1),
                    seed=SEED,
                    draws=draws,
                )
            )
    return out


def f1(x):
    y = x[..., 1:].reshape(*x.shape[:-1], -1, 2)
    return 200 * y[..., 1] / np.maximum(y[..., 0] + x[..., 0, None], 1e-14)


def report(k, data, draws=DRAWS):
    h, p, q = unpack(data)
    n = h[:, 0].astype(int)
    aa = np.column_stack([h[:, 2], q[:, :, :2].reshape(len(h), -1)])
    ans = f1(aa.sum(0))
    y = f1(cluster_boot(aa, n, draws=draws))
    targets = joins(NAMES)
    controls = sets(NAMES)
    item = paired(k, n, ans, y, NAMES, targets, controls, "short_f1", draws)
    # Sensitivity to stopping and threshold changes.
    for j, key in ((1, "continued"), (2, "recalibrated")):
        pos = PRE + MAIN + j * len(FAMILY)
        item.extend(
            paired(k, n, ans, y, NAMES, {key: pos}, {"primary": [PRE + MAIN]}, "short_f1", draws)
        )
    del y
    ptr = joins(ABOUT)
    group = sets(ABOUT)
    for i, tag in enumerate(("literal", "multi_found")):
        a = p[:, :, i]
        x = 100 * a.sum(0) / n.sum()
        v = 100 * cluster_boot(a, n, draws=draws)
        item.extend(paired(k, n, x, v, ABOUT, ptr, group, tag, draws))
    width = rows(k, n, list(ABOUT), draws, p[:, :, 2:], ptr, group, "named")
    return item, width
