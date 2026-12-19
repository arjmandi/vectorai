"""Grade new guards paired to all historical displays, preserving every duplicate decision."""

from hashlib import sha256

import numpy as np

from .caraway_stats import DRAWS, group_ids
from .guten import WIDTHS, check
from .moringa_panel import align, summed
from .moringa_panel import restore as previous
from .nutmeg import BASE, PRIMARY, RULES
from .nutmeg_place import CHOICE, DIRECT, FOCUS, INDEX, NAMES, NESTED
from .nutmeg_reference import COUNT, MEASURES, PAST
from .nutmeg_zoom import ADDED, DUPLICATE, OLD_INDEX, SHIFT, STATS
from .oregano import ARMS
from .oregano_display import MENU
from .oregano_stats import rows
from .tarragon_stats import PANELS

ORDER = np.zeros(len(NAMES), "i")
ORDER[DUPLICATE] = PAST + OLD_INDEX
ORDER[ADDED] = COUNT + np.arange(len(ADDED))
NEW = tuple(NAMES[i] for i in ADDED)
SAME = ORDER[INDEX[:, :, CHOICE]]


def fingerprint(*seq):
    """Rows were checked in full by the historical ledger. Bind the same pair for each new row."""
    out = np.empty((len(seq[0]), 32), "u1")
    for j, row in enumerate(zip(*seq, strict=True)):
        h = sha256()
        for v in row:
            check(v.dtype == np.dtype("i2") and v.ndim == 1)
            h.update(v.tobytes())
        out[j] = np.frombuffer(h.digest(), "u1")
    return out


def pack(part, ref, earlier, recent, extra, fees, shifts):
    x = ref["flags"]
    check(extra.shape == (len(x), len(MEASURES), len(ADDED), 3))
    check(np.array_equal(ref["direct"][ORDER[DUPLICATE]], DIRECT[DUPLICATE]))
    result = dict(
        names=np.r_[ref["names"], np.array(NEW)],
        order=ORDER,
        direct=np.r_[ref["direct"], DIRECT[ADDED]],
        matched=ref["matched"],
    )
    for k, j in zip(PANELS[part], (np.ones(len(x), bool), x, ~x), strict=False):
        g = group_ids(ref["groups"][j])
        a = summed(g, [ref["head"][j], ref["hits"][j], ref["left"][j]])
        b = summed(g, [ref["right"][j]])
        keys = fingerprint(a, b)
        del a, b
        old = fingerprint(earlier[k], recent[k])
        result[k] = align(old, keys, summed(g, [extra[j]]))
        result[k + "_cost"] = fees[k]
        result[k + "_changes"] = shifts[k]
    return result


def restore(d, earlier, recent, k):
    a, x, y, z = previous(recent, earlier, k)
    t = d[k].reshape(len(a), len(MEASURES), len(ADDED), 3)
    check(np.array_equal(d["order"], ORDER) and tuple(d["names"][COUNT:]) == NEW)
    check(np.array_equal(d["names"][:COUNT], np.r_[earlier["names"], recent["names"]]))
    check(
        (t >= 0).all()
        and (t <= a[:, 0, None, None, None]).all()
        and (t[:, 0] <= a[:, 3, None, None]).all()
    )
    check(
        (t[:, 1] <= a[:, 1, None, None]).all() and (t[:, 2] <= np.minimum(t[:, 0], t[:, 1])).all()
    )
    check((t[:, 5] <= np.minimum(t[:, 0], t[:, 4])).all() and (t[:, 4] <= t[:, 3]).all())
    check(np.array_equal(d["direct"][ORDER], DIRECT))
    check(d[k + "_cost"].shape == (len(NAMES), 3, len(STATS)))
    check(d[k + "_changes"].shape == (len(NAMES), 3, len(SHIFT)))
    return a, x, y, z, t


def summary(d, earlier, recent, k):
    a, _, y, _, t = restore(d, earlier, recent, k)
    active = np.empty((len(MEASURES), len(NAMES), 3), "i8")
    active[:, DUPLICATE] = y.sum(0)[:, OLD_INDEX]
    active[:, ADDED] = t.sum(0)
    n, long, short, text = map(int, a.sum(0))
    out = []
    for arm, guard, policy in np.ndindex(INDEX.shape):
        h = INDEX[arm, guard, policy]
        base = INDEX[arm, BASE, policy]
        for j, w in enumerate(WIDTHS):
            v = dict(zip(MEASURES, map(int, active[:, h, j]), strict=True))
            c = dict(zip(STATS, map(int, d[k + "_cost"][h, j]), strict=True))
            s = dict(zip(SHIFT, map(int, d[k + "_changes"][h, j]), strict=True))
            check(c["words"] <= n * w and s["gained"] - s["lost"] == v["text"] - active[0, base, j])
            check(s["name_gain"] - s["name_loss"] == v["correct"] - active[5, base, j])
            check(s["net_clean"] == s["gained"] - s["lost"] - s["gain_missing"] + s["loss_missing"])
            out.append(
                dict(
                    part=k,
                    titles=len(a),
                    n=n,
                    long=long,
                    short=short,
                    text_n=text,
                    arm=ARMS[arm],
                    guard=RULES[guard],
                    policy=MENU[policy],
                    width=w,
                    direct=int(DIRECT[h]),
                    nested=int(NESTED[h]),
                    **v,
                    **c,
                    **s,
                    coverage=100 * v["text"] / n,
                    named_f1=200 * v["correct"] / max(1, v["delivered"] + short),
                )
            )
    return out


def groups(d):
    direct = d["direct"]
    r = ORDER[INDEX[:, PRIMARY]].ravel()
    broad = np.arange(len(d["names"]))
    return dict(
        direct=np.flatnonzero(direct),
        prior=np.flatnonzero(direct[:COUNT]),
        original_wide=np.flatnonzero(d["matched"]),
        same_guard=r[direct[r]],
        same_guard_nested=r[(DIRECT & NESTED)[INDEX[:, PRIMARY]].ravel()],
        old_wide=[SAME[1, BASE]],
        current_direct=[SAME[0, PRIMARY]],
        same_rule=[v for v in SAME[1] if v != ORDER[FOCUS]],
        all_other=broad[broad != ORDER[FOCUS]],
    )


def contrasts(k, n, names, draws, x, metric):
    """A fixed selector against wide protection on the exact same reader, plus same-guard rivals."""
    out = []
    values = x[:, ORDER - (0 if x.shape[1] == len(names) else PAST)]
    for arm in range(len(ARMS)):
        target = {RULES[r]: int(INDEX[arm, r, CHOICE]) for r in range(len(RULES)) if r != BASE}
        points = INDEX[arm, :, CHOICE]
        out += rows(
            k,
            n,
            np.array(NAMES)[points],
            draws,
            values[:, points],
            {key: list(points).index(h) for key, h in target.items()},
            {"wide_" + ARMS[arm]: [BASE]},
            metric,
        )
    for r, guard in enumerate(RULES):
        ix = INDEX[:, r].ravel()
        i = int(INDEX[1, r, CHOICE])
        only = dict(
            within=np.flatnonzero(DIRECT[ix]),
            within_nested=np.flatnonzero(DIRECT[ix] & NESTED[ix]),
            direct_copy=[CHOICE],
            within_other=np.flatnonzero(ix != i),
        )
        out += rows(
            k,
            n,
            np.array(NAMES)[ix],
            draws,
            values[:, ix],
            {guard: list(ix).index(i)},
            only,
            metric,
        )
    return out


def paired(d, earlier, recent, k, draws=DRAWS):
    a, x, y, z, t = restore(d, earlier, recent, k)
    n = a[:, 0].astype(int)
    names = d["names"]
    out = []
    for i, metric in enumerate(MEASURES):
        start = 0 if i == 0 else PAST
        blocks = [y[:, i], z[:, i], t[:, i]]
        if not i:
            blocks.insert(0, x)
        v = np.concatenate(blocks, 1)
        comparison = {
            key: np.asarray([j - start for j in sub if j >= start])
            for key, sub in groups(d).items()
        }
        out += rows(
            k, n, names[start:], draws, v, {"primary": ORDER[FOCUS] - start}, comparison, metric
        )
        if i in (0, 1, 2, 5):
            out += contrasts(k, n, names, draws, v, metric)
    return out
