"""Pair earlier anonymous title totals to the new displays without exposing source keys."""

import hashlib

import numpy as np

from .caraway_stats import DRAWS, aggregate, cluster_boot, group_ids
from .guten import WIDTHS, check
from .lupine_stats import f1
from .lupine_stats import paired as compare
from .moringa_grade import MEASURES, MULTI, TRANSITIONS, summary_trace
from .moringa_layout import FOCUS, METHODS, NAMES, PRIMARY, Case, Method
from .oregano_display import NAMES as OLDER
from .oregano_panel import HEAD, PAST
from .oregano_panel import restore as prior
from .oregano_stats import rows
from .oregano_zoom import COSTS
from .tarragon_stats import PANELS

BEGIN = PAST + len(OLDER)
AUX = tuple(MEASURES.index(k) for k in MULTI)
DIRECT = np.asarray([m.direct for m in METHODS], bool)
MATCHED = np.asarray([m.matched for m in METHODS], bool)


def align(frozen, old, more):
    """Match exact rows. Resolve multiplicities by new anonymous evidence alone."""
    check(old.shape == frozen.shape and old.dtype == frozen.dtype and len(more) == len(old))

    def keys(x):
        return [hashlib.sha256(row.tobytes()).digest() for row in x]

    a, b, c = keys(frozen), keys(old), keys(more)
    order = sorted(range(len(b)), key=lambda i: (b[i], c[i]))
    ix = np.empty(len(b), "i")
    for v, w in zip(sorted(range(len(a)), key=a.__getitem__), order, strict=True):
        check(a[v] == b[w] and np.array_equal(frozen[v], old[w]))
        ix[v] = w
    return more[ix]


def summed(g, blocks):
    """Merge in bounded memory, checking that the narrow representation cannot wrap."""
    check(np.bincount(g).max() < 32768)
    out = np.empty((int(max(g)) + 1, sum(np.prod(x.shape[1:], dtype=int) for x in blocks)), "i2")
    n = 0
    for b in blocks:
        x = b.reshape(len(g), -1)
        for start in range(0, x.shape[1], 768):
            m = aggregate(g, x[:, start : start + 768])
            check((m >= 0).all() and (m < 32768).all())
            out[:, n : n + m.shape[1]] = m
            n += m.shape[1]
    check(n == out.shape[1])
    return out


def pack(part, past, earlier, left, fees, current, costs, multi, transitions, trace):
    check(
        tuple(earlier["names"][:PAST]) == tuple(past["names"])
        and tuple(earlier["names"][PAST:]) == OLDER
    )
    check(np.array_equal(earlier["direct"][:PAST], past["direct"]))
    check(np.array_equal(earlier["matched"][:PAST], past["matched"]))
    check(
        earlier["direct"].sum() == 2046 and (earlier["matched"] & earlier["direct"]).sum() == 1243
    )
    mask = past["flags"]
    out = dict(names=np.asarray(NAMES), direct=DIRECT, matched=MATCHED)
    for k, j in zip(PANELS[part], (np.ones(len(mask), bool), mask, ~mask), strict=False):
        g = group_ids(past["groups"][j])
        old = summed(g, [past["head"][j], past["hits"][j], left[j]])
        check(np.array_equal(earlier[k + "_cost"], fees[j].sum(0)))
        new = summed(g, [current[j]])
        out[k] = align(earlier[k], old, new)
        del old, new
        out[k + "_cost"] = costs[j].sum(0)
        out[k + "_multi"] = current[j & multi].sum(0)[list(AUX)]
        out[k + "_lists"] = np.array([np.sum(j & multi)])
        out[k + "_changes"] = transitions[j].sum(0)
        # The numerical trace is regenerated on verification. Retain the compact summaries for replay.
        distilled = summary_trace(k, trace[j])
        out[k + "_fields"] = np.array(list(distilled[0]))
        out[k + "_solver"] = np.array([[str(v) for v in r.values()] for r in distilled])
    return out


def restore(d, earlier, k):
    a, x, y = prior(earlier, k)
    z = d[k].reshape(len(a), len(MEASURES), len(METHODS), 3)
    check(
        tuple(d["names"]) == NAMES
        and np.array_equal(d["direct"], DIRECT)
        and np.array_equal(d["matched"], MATCHED)
    )
    check(
        (z >= 0).all()
        and (z <= a[:, 0, None, None, None]).all()
        and (z[:, 0] <= a[:, 3, None, None]).all()
    )
    check(
        (z[:, 1] <= a[:, 1, None, None]).all() and (z[:, 2] <= np.minimum(z[:, 0], z[:, 1])).all()
    )
    check((z[:, 5] <= np.minimum(z[:, 0], z[:, 4])).all() and (z[:, 4] <= z[:, 3]).all())
    check(d[k + "_cost"].shape == (len(METHODS), 3, len(COSTS)))
    check(d[k + "_multi"].shape == (len(MULTI), len(METHODS), 3))
    check(d[k + "_changes"].shape == (len(TRANSITIONS), 3))
    return a, x, y, z


def summary(d, earlier, k):
    a, _, _, z = restore(d, earlier, k)
    head = dict(zip(HEAD, map(int, a.sum(0)), strict=True))
    t = z.sum(0)
    lists = int(d[k + "_lists"][0])
    out = []
    for i, name in enumerate(NAMES):
        for j, w in enumerate(WIDTHS):
            v = dict(zip(MEASURES, map(int, t[:, i, j]), strict=True))
            c = dict(zip(COSTS, map(int, d[k + "_cost"][i, j]), strict=True))
            u = {"list_" + h: int(d[k + "_multi"][r, i, j]) for r, h in enumerate(MULTI)}
            check(c["words"] <= head["n"] * w and all(q <= lists for q in u.values()))
            out.append(
                dict(
                    part=k,
                    titles=len(a),
                    name=name,
                    width=w,
                    direct=int(DIRECT[i]),
                    matched=int(MATCHED[i]),
                    nested=int(METHODS[i].nested),
                    **head,
                    **v,
                    **c,
                    lists=lists,
                    **u,
                    coverage=100 * v["text"] / head["n"],
                    named_f1=200 * v["correct"] / max(1, v["delivered"] + head["short"]),
                )
            )
    return out


def changes(d, earlier, k):
    a, _, _, z = restore(d, earlier, k)
    first = METHODS.index(Method(PRIMARY, "cross", "first"))
    out = []
    for i, w in enumerate(WIDTHS):
        r = dict(zip(TRANSITIONS, map(int, d[k + "_changes"][:, i]), strict=True))
        before = z[:, 0, first, i].sum()
        after = z[:, 0, FOCUS, i].sum()
        check(after - before == r["gained"] - r["lost"])
        check(
            z[:, 5, FOCUS, i].sum() - z[:, 5, first, i].sum() == r["named_gain"] - r["named_loss"]
        )
        check(r["protected"] + r["unavailable"] == a[:, 0].sum())
        out.append(
            dict(
                part=k,
                n=int(a[:, 0].sum()),
                titles=len(a),
                width=w,
                initial=int(before),
                final=int(after),
                **r,
            )
        )
    return out


def solver(d, earlier, k):
    keys = d[k + "_fields"]
    out = [dict(zip(keys, row, strict=True)) for row in d[k + "_solver"]]
    check(all(r["part"] == k and int(r["n"]) == earlier[k][:, 0].sum() for r in out))
    return out


def groups(earlier, start=0):
    d = np.r_[earlier["direct"][start:], DIRECT]
    matched = np.r_[earlier["matched"][start:], MATCHED] & d
    n = BEGIN - start
    check(n > 0 and len(d) == n + len(METHODS))

    def single(f="complete", r="pinned", k="cross", p="17"):
        return [n + METHODS.index(Method(Case(f, r), k, p))]

    def same(k=None):
        return [
            n + i
            for i, m in enumerate(METHODS)
            if m.case == PRIMARY and m.direct and (k is None or m.kind == k)
        ]

    return dict(
        direct=np.flatnonzero(d),
        matched=np.flatnonzero(matched),
        prior=np.flatnonzero(d[:n]),
        prior_matched=np.flatnonzero(matched[:n]),
        new_direct=n + np.flatnonzero(DIRECT),
        new_matched=n + np.flatnonzero(MATCHED),
        same=same(),
        first=single(p="first"),
        page=single("page"),
        identity=single("identity"),
        coarse=single("coarse"),
        endpoints=same("ends"),
        outer=same("outer"),
        within=same("parts"),
        cyclic=single(k="cycle"),
        independent=single(p="independent"),
        five=single(p="5"),
        nine=single(p="9"),
        adaptive=single(p="adaptive"),
        one=single(r="one"),
        unpinned=single(r="unpinned"),
        cue=single(r="cue"),
        all_other=np.flatnonzero(np.arange(len(d)) != n + FOCUS),
    )


def paired(d, earlier, k, draws=DRAWS):
    a, x, y, z = restore(d, earlier, k)
    names = np.r_[earlier["names"], d["names"]]
    n = a[:, 0].astype(int)
    out = rows(
        k,
        n,
        names,
        draws,
        np.concatenate([x, y[:, 0], z[:, 0]], 1),
        {"primary": BEGIN + FOCUS},
        groups(earlier),
        "text",
    )
    sub = groups(earlier, PAST)
    target = {"primary": len(OLDER) + FOCUS}
    for i, metric in enumerate(MEASURES[1:], 1):
        outcomes = np.concatenate([y[:, i], z[:, i]], 1)
        out += rows(k, n, names[PAST:], draws, outcomes, target, sub, metric)
    return out


def answers(d, earlier, k, draws=DRAWS):
    a, _, y, z = restore(d, earlier, k)
    n = a[:, 0].astype(int)
    names = np.r_[earlier["names"][PAST:], d["names"]]
    pools = groups(earlier, PAST)
    out = []
    for j, w in enumerate(WIDTHS):
        v = np.concatenate([y[:, 4:6, :, j], z[:, 4:6, :, j]], axis=2).transpose(0, 2, 1)
        # For F1 deduplicate pairs of title vectors together to keep each denominator attached.
        unique = {}
        index = []
        chosen = []
        for i, col in enumerate(v.transpose(1, 0, 2)):
            key = col.tobytes()
            if key not in unique:
                unique[key] = len(unique)
                chosen.append(i)
            index.append(unique[key])
        counts = np.column_stack([a[:, 2], v[:, chosen].reshape(len(a), -1)])
        pos = f1(counts.sum(0))[index]
        trial = f1(cluster_boot(counts, n, draws=draws))[:, index]
        for r in compare(
            k, n, pos, trial, names, {"primary": len(OLDER) + FOCUS}, pools, "named_f1", draws
        ):
            out.append(dict(width=w, **r))
    return out
