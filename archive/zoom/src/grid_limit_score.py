"""Lower and upper limits for choosing a resolution after seeing the answer."""

import numpy as np

from .grid_limit import COARSE, KINDS, PROBE
from .grid_limit_read import modes
from .response_audit import NODES, SOURCES, WRITE, check, stamp
from .response_display import Method
from .response_score import paired, rate


def labels():
    return ["direct" if k == 0 else s + str(k) for s, k in modes()]


def correct(ordinal, masks, gold):
    """Correct if any of the first three is marked. All copies count equally."""
    check(ordinal.ndim == 4 and ordinal.shape[1:] == (2, len(gold), 3))
    check(masks.shape == (4, len(gold), gold.shape[1]) and masks.dtype == gold.dtype == bool)
    check(int(ordinal.min()) >= 0 and int(ordinal.max()) < gold.shape[1])
    check(np.all(np.diff(np.sort(ordinal.astype("i"), axis=-1), axis=-1) > 0))
    check((masks.sum(-1) >= 3).all() and gold.any(axis=1).all())
    real = gold[np.arange(len(gold))[:, None], ordinal].any(axis=-1)
    loose = np.any(gold[None, :, :] & masks, axis=-1)
    counts = masks.sum(-1).astype("H")
    return (
        real.transpose(2, 1, 0),
        loose.reshape(2, 2, -1).transpose(2, 1, 0),
        counts.reshape(2, 2, -1).transpose(2, 1, 0),
    )


def validate(a, old):
    check(list(a["names"]) == labels())
    check(
        tuple(a["writers"]) == SOURCES
        and tuple(a["addresses"]) == WRITE
        and tuple(a["families"]) == KINDS
    )
    check(np.array_equal(a["book"], old["book"]) and np.array_equal(a["hops"], old["hops"]))
    check(len(a["book"]) == 406 and int((a["hops"] == 4).sum()) == 105)
    hit = a["hit"]
    bound = a["bound"]
    count = a["count"]
    check(hit.dtype == bound.dtype == np.bool_ and hit.shape == (406, 4, 2, 535))
    check(bound.shape == count.shape == (406, 4, 2, 2) and (count >= 3).all())
    score = old["values"][:, :, list(old["fields"]).index("any3")]
    index = {k: i for i, k in enumerate(old["labels"])}
    check(np.array_equal(a["hidden"], score[:, index["hidden__hidden__hidden__packed"]]))
    repeated = 0
    for i, w in enumerate(SOURCES):
        for j, t in enumerate(WRITE):
            for h, (k, n) in enumerate(modes()):
                if n in NODES or n == 0:
                    g = Method(w, t, labels()[h], "packed").name()
                    check(np.array_equal(hit[:, i, j, h], score[:, index[g]]), w, t, n)
                    repeated += 1
                if n in PROBE or n == -1:
                    limits = bound[:, i, j, KINDS.index(k)]
                    fixed = count[:, i, j, KINDS.index(k)] == 3
                    check((~hit[:, i, j, h] | limits).all(), w, t, k, n)
                    check((hit[fixed, i, j, h] == limits[fixed]).all())
    check(repeated == 184)
    return repeated


def groups(a):
    s = np.asarray([k for k, _ in modes()])
    r = np.asarray([n for _, n in modes()])
    coarse = np.isin(r, COARSE)
    check(coarse.sum() == 510 and np.isin(r, PROBE).sum() == 22 and (r == -1).sum() == 2)
    hit = a["hit"]
    bound = a["bound"]
    check(hit.shape[1:] == (4, 2, 535) and bound.shape[1:] == (4, 2, 2))
    yield "direct", hit[:, :, :, r == 0], None
    yield "prior", hit[:, :, :, np.isin(r, (*NODES, 0))], None
    for i, k in enumerate(KINDS):
        used = s == k
        allowed = bound[:, :, :, i]
        yield k + "_coarse", hit[:, :, :, used & coarse], None
        yield k + "_limit", hit[:, :, :, used & (r == -1)], None
        yield k + "_fine", hit[:, :, :, used & ~coarse], allowed
        yield k + "_all", hit[:, :, :, used], allowed
    yield "all_fine", hit[:, :, :, ~coarse & (r != 0)], bound
    yield "all_with_direct", hit, bound


def credits(a):
    for name, v, extra in groups(a):
        u = v.reshape(len(v), -1)
        sure = np.any(u, axis=1)
        upper = sure if extra is None else sure | extra.reshape(len(v), -1).any(axis=1)
        check((~sure | upper).all())
        yield name, u, sure, upper


def masks(a):
    return [("all", np.ones(len(a["book"]), bool)), ("four", a["hops"] == 4)]


def tally(a):
    for name, m in masks(a):
        hit = a["hit"][m]
        totals = hit.sum(axis=0)
        for j, (k, r) in enumerate(modes()):
            x = totals[:, :, j]
            i, t = np.unravel_index(x.argmax(), x.shape)
            yield dict(
                part=name,
                n=int(m.sum()),
                kind=k,
                nodes=r,
                best=int(x[i, t]),
                writer=SOURCES[i],
                address=WRITE[t],
                union=int(hit[:, :, :, j].any(axis=(1, 2)).sum()),
                **{
                    f"{w}_{a}": int(x[u, v])
                    for u, w in enumerate(SOURCES)
                    for v, a in enumerate(WRITE)
                },
            )


def summaries(a):
    room = [("pooled", np.ones(len(a["book"]), bool))]
    room.extend((int(b), a["book"] == b) for b in np.unique(a["book"]))
    for label, which in room:
        for part, scope in masks(a):
            mask = which & scope
            if not mask.any():
                continue
            base = a["hidden"][mask]
            for name, u, lower, cap in credits(a):
                lo = lower[mask]
                hi = cap[mask]
                yield dict(
                    book=label,
                    part=part,
                    n=int(mask.sum()),
                    choices=name,
                    observed_actions=u.shape[1],
                    fixed_best=int(u[mask].sum(0).max()),
                    measured_union=int(lo.sum()),
                    upper=int(hi.sum()),
                    unresolved=int((hi & ~lo).sum()),
                    hidden=int(base.sum()),
                    both_upper=int((hi & base).sum()),
                    only_upper=int((hi & ~base).sum()),
                    only_hidden=int((~hi & base).sum()),
                    excluded=int((~hi).sum()),
                    sha=stamp(dict(attained=lo, permitted=hi)),
                )


def effects(a):
    for tag, mask in masks(a):
        for kind in ("questions", "books"):
            weights = paired(a["book"], kind, mask)
            benchmark = weights @ a["hidden"][mask]
            for label, _, lower, upper in credits(a):
                for nature, vector in (("measured", lower), ("upper", upper)):
                    x = weights @ vector[mask]
                    yield dict(
                        cluster=kind,
                        part=tag,
                        n=int(mask.sum()),
                        choices=label,
                        quantity=nature,
                        **rate(x, benchmark),
                    )
