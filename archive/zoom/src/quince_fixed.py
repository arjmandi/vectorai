"""Exact per-article accounting for every depth and the strongest fixed mixture."""

import numpy as np

from .guten import check
from .mango import DECODERS, MODES
from .mango_grade import FIELDS, QUALITY, denominators
from .mango_replay import DESIGN, N_FIXED, REFERENCE
from .pear_budget import mixture
from .quince import BONUS, PREMIUMS, PROFILES, closing, winners
from .yew import METHODS

FREE = len(MODES) * len(DECODERS)
STEP = FREE + len(METHODS) * len(BONUS) * 8
SIZE = N_FIXED + STEP * len(PROFILES)


def details(i):
    check(0 <= i < SIZE)
    if i < N_FIXED:
        _, mode, name, tag, _, bill, r = DESIGN[i]
        u = v = bonus = 0
        depth = bill // 8
    else:
        pos, q = divmod(i - N_FIXED, STEP)
        name, u, v = PROFILES[pos]
        if q < FREE:
            a, b = divmod(q, len(DECODERS))
            mode, tag = MODES[a], DECODERS[b]
            r = -1
            bonus = depth = 0
        else:
            group, k = divmod(q - FREE, 8)
            r, b = divmod(group, len(BONUS))
            depth = k + 1
            bonus = BONUS[b]
            mode = "reader"
            tag = "paid"
    return dict(
        index=i, ordering=name, u=u, v=v, bonus=bonus, mode=mode, decoder=tag, reader=r, depth=depth
    )


def combine(tags, ids, late, hard):
    n = len(ids)
    count = int(ids.max()) + 1
    check(count == 48 and not (ids < 0).any())
    bill = np.stack(
        [np.bincount(ids[mask], minlength=count) for mask in (np.ones(n, bool), late, hard)], axis=1
    )
    check(np.array_equal(tags, bill))
    return bill


def article(values, ids):
    return np.stack([np.bincount(ids, weights=x, minlength=48) for x in values], axis=1)


def payments(d, a, raw, work, score, group, cluster, stamp):
    """Stream plans by committed ranking. A prefix can use only its own results."""
    n = len(cluster)
    j = np.arange(n)
    late, hard = group["late"], group["hard"]
    limits = combine(stamp["limit"], cluster, late, hard)
    f1, gold, exact = score
    check(f1.shape == gold.shape == exact.shape == (FREE + len(METHODS), n, 8))
    check((f1 >= 0).all() and (f1 <= 1).all() and np.all(gold == gold[:1]))
    out = np.empty((SIZE, 48, len(FIELDS)), float)
    out[:N_FIXED] = stamp["values"][:N_FIXED]
    ones = np.ones(n, "i")
    blank = np.zeros((n, 2), "i8")

    def record(idx, r, rank, k, cost):
        f = f1[r, j, rank]
        s = gold[r, j, rank]
        out[idx] = article(
            (
                f,
                s,
                f * late,
                f * hard,
                exact[r, j, rank],
                f * s,
                ones * k,
                cost[:, 0],
                cost[:, 1],
                ones * (k == 0),
                ones * (k > 1),
            ),
            cluster,
        )

    z = N_FIXED
    for i, (_, u, v) in enumerate(PROFILES):
        order = a["order"][i]
        premium = a["premium"][PREMIUMS.index((u, v))]
        for r in range(FREE):
            record(z, r, order[:, 0], 0, blank)
            z += 1
        for r in range(len(METHODS)):
            value = closing(d["prior"], raw[r], premium)
            choices = winners(order, value)
            charges = work[r, j[:, None], order].cumsum(axis=1)
            check(np.array_equal(charges[:, -1], work[r].sum(axis=1)))
            for best in choices:
                for k in range(8):
                    record(z, FREE + r, best[:, k], k + 1, charges[:, k])
                    z += 1
        check(z == N_FIXED + (i + 1) * STEP)
    check(z == SIZE)
    checks(out, limits)
    return out


def checks(out, limits):
    sizes = limits[:, 0]
    depth = np.asarray([details(i)["depth"] for i in range(len(out))])
    check(
        out.shape == (SIZE, len(sizes), len(FIELDS)) and np.isfinite(out).all() and (out >= 0).all()
    )
    check(np.array_equal(out[:, :, 6], depth[:, None] * sizes))
    check((out[:, :, :4] <= limits[:, [0, 0, 1, 2]] + 1e-10).all())
    check(
        (out[:, :, 4] <= out[:, :, 0] + 1e-10).all()
        and (out[:, :, 5] <= out[:, :, 0] + 1e-10).all()
    )
    check(np.array_equal(out[:, :, 9], (depth[:, None] == 0) * sizes))
    check(np.array_equal(out[:, :, 10], (depth[:, None] > 1) * sizes))
    check((out[depth == 0, :, 7:9] == 0).all() and (out[depth > 0, :, 7:9] > 0).all())


def pack(x, limits):
    """Lossless dictionary per article. Keep cost columns and binary64 score sums."""
    dictionary = []
    code = []
    ptr = [0]
    for values in x.transpose(1, 0, 2):
        v = np.ascontiguousarray(values)
        rec = v.view(f"V{v.shape[1] * v.dtype.itemsize}").ravel()
        _, ix, inv = np.unique(rec, return_index=True, return_inverse=True)
        dictionary.append(v[ix])
        code.append(inv)
        ptr.append(ptr[-1] + len(ix))
    check(max(np.diff(ptr)) <= 65536)
    return dict(
        limit=limits,
        dicts=np.concatenate(dictionary),
        ptr=np.array(ptr, "i"),
        codes=np.array(code, "u2"),
    )


def unpack(d):
    v, c, p = d["dicts"], d["codes"], d["ptr"]
    check(
        p.shape == (len(c) + 1,)
        and p[0] == 0
        and p[-1] == len(v)
        and np.all(c < np.diff(p)[:, None])
    )
    return v[(c + p[:-1, None]).T]


def summary(stage, limit, values):
    x = values.sum(1) / denominators(limit)
    rows = []
    for k in range(9):
        same = np.flatnonzero(x[:, 6] == k)
        for group, ix in (("earlier", same[same < N_FIXED]), ("expanded", same)):
            for j, label in enumerate(QUALITY):
                i = int(ix[x[ix, j].argmax()])
                rows.append(
                    dict(
                        stage=stage,
                        controls=group,
                        n=len(ix),
                        objective=label,
                        **details(i),
                        **dict(zip(FIELDS, x[i], strict=True)),
                    )
                )
    return rows


def frontier(stage, limit, values):
    x = values.sum(1) / denominators(limit)
    out = []
    for tol in (0.0, 0.01):
        floor = x[REFERENCE, :4] - tol
        for group, ix in (
            ("all", np.arange(len(x))),
            ("full", np.array([i for i in range(len(x)) if details(i)["reader"] < 2])),
        ):
            q = x[ix, :4]
            bill = x[ix, 6]
            opt = mixture(q, bill + 1, floor)
            check(opt.feasible and abs(opt.lower - opt.upper) < 1e-7)
            keep = np.flatnonzero(opt.weight > 0)
            feasible = (q + 1e-12 >= floor).all(1)
            fixed = bill[feasible].min()
            check(fixed >= opt.lower - 1 - 1e-8 and (opt.weight @ q + 2e-8 >= floor).all())
            for j in keep:
                i = int(ix[j])
                out.append(
                    dict(
                        stage=stage,
                        comparison=group,
                        n=len(ix),
                        tolerance=tol,
                        fixed=fixed,
                        lower=opt.lower - 1,
                        upper=opt.upper - 1,
                        share=opt.weight[j],
                        **details(i),
                        **dict(zip(QUALITY, opt.mean, strict=True)),
                        **{
                            "dual_" + key: v for key, v in zip(QUALITY, opt.multiplier, strict=True)
                        },
                    )
                )
    return out
