"""Paired whole-cluster intervals and test-time envelopes with one or three settings."""

import numpy as np

from .guten import WIDTHS
from .scope_pair import check
from .xp_budget import labels, variants

DRAWS = 10000
SEEDS = {"books": 681397, "scope": 681398}


def membership(book):
    n = len(variants(book))
    return dict(
        nested=list(range(n - 2)),
        independent=list(range(n, 2 * n - 2)),
        controls=[n - 2, n - 1],
        withdraw_controls=[2 * n - 2, 2 * n - 1],
    )


def weights(task, n, draws=DRAWS):
    check(n > 1 and draws > 0 and n < 32768)
    gen = np.random.default_rng(SEEDS[task])
    out = np.ones((draws + 1, n), dtype="i2")
    for start in range(1, len(out), 192):
        end = min(start + 192, len(out))
        ran = gen.integers(0, n, (end - start, n))
        offsets = ran + np.arange(end - start)[:, None] * n
        out[start:end] = np.bincount(offsets.ravel(), minlength=(end - start) * n).reshape(-1, n)
    check((out >= 0).all() and (out.sum(1) == n).all() and (out[0] == 1).all())
    return out


def draw(w, counts, denom):
    n, k, r = counts.shape
    check(n == len(denom) == w.shape[1] and r == 3 and k > 0)
    check((counts >= 0).all() and (counts <= denom[:, None, None]).all() and (denom >= 0).all())
    check(counts.dtype.kind in "iu" and denom.dtype.kind in "iu")
    flat = np.column_stack((denom, counts.reshape(n, -1))).astype(float)
    needed = int(denom.max()) * n
    check(needed * 3 < 2**53 and 0 < needed < 2**31)
    out = np.empty((len(w), k, 3), "i4")
    base = np.empty(len(w), "i4")
    for a in range(0, len(w), 256):
        sl = slice(a, a + 256)
        x = w[sl].astype(float) @ flat
        base[sl] = x[:, 0]
        out[sl] = x[:, 1:].reshape(-1, k, 3)
    check((base > 0).all() and int(base[0]) == int(denom.sum()))
    check(np.array_equal(out[0], counts.sum(0)))
    return out, base


def winners(total, ids, kind):
    check(kind in ("single", "level") and len(set(ids)) == len(ids) > 0)
    values = total[:, ids]
    if kind == "single":
        # All three denominators are identical, so integer totals determine the best mean.
        index = np.repeat(values.sum(2).argmax(1)[:, None], 3, axis=1)
    else:
        index = values.argmax(1)
    rank = np.asarray(ids)[index]
    out = total[np.arange(len(total))[:, None], rank, np.arange(3)]
    if kind == "single":
        check(np.array_equal(out.sum(1), values.sum(2).max(1)))
    else:
        check(np.array_equal(out, values.max(1)))
    return out, rank


def limits(delta):
    check(delta.shape[1] == 4 and np.isfinite(delta).all() and len(delta) >= 3)
    q = np.array([0.025, 0.025 / 4, 0.025 / 8])
    return np.quantile(delta[1:], np.column_stack((q, 1 - q)).ravel(), axis=0).T


def contrast(obs, base, names, reference, ids, kind, task, metric, tag):
    check(reference not in ids and len(names) == obs.shape[1])
    check(len(set(names)) == len(names))
    ours = obs[:, reference]
    rival, ix = winners(obs, ids, kind)
    raw = ours - rival
    stat = np.column_stack((raw, raw.mean(1))) * (100.0 / base[:, None])
    intervals = limits(stat)
    check(np.isclose(stat[0, 3], stat[0, :3].mean()))
    d = len(obs) - 1
    total = int(base[0])
    rows = []
    for j, w in enumerate((*map(str, WIDTHS), "mean")):
        sel = ix[:1, j].tolist() if j < 3 else ix[0].tolist()
        seen = ix[1:, j : j + 1] if j < 3 else ix[1:]
        joint = int(np.all(seen == np.array(sel), axis=1).sum())
        a = int(ours[0, j] if j < 3 else ours[0].sum())
        b = int(rival[0, j] if j < 3 else rival[0].sum())
        num = total if j < 3 else total * 3
        check(np.isclose(stat[0, j], (a - b) * 100 / num, atol=1.0e-12))
        lo, hi, lo4, hi4, lo8, hi8 = intervals[j]
        check(lo8 <= lo4 <= lo <= hi <= hi4 <= hi8)
        rows.append(
            dict(
                task=task,
                metric=metric,
                comparison=tag,
                reference=names[reference],
                pool=len(ids),
                aggregation=kind,
                width=w,
                observed="+".join(dict.fromkeys(names[k] for k in sel)),
                same_winner=joint,
                draws=d,
                reference_hits=a,
                other_hits=b,
                n=num,
                reference_pct=100 * a / num,
                other_pct=100 * b / num,
                delta_pp=stat[0, j],
                low=lo,
                high=hi,
                low4=lo4,
                high4=hi4,
                low8=lo8,
                high8=hi8,
                positive=int((stat[1:, j] > 0).sum()),
                tie=int((stat[1:, j] == 0).sum()),
                negative=int((stat[1:, j] < 0).sum()),
            )
        )
    return rows


def validate_choices(task, indices):
    book = task == "books"
    menu = membership(book)
    check(len(indices) == 2 and len(labels(book)) == sum(map(len, menu.values())))
    check(indices[0] in menu["nested"] and indices[1] in menu["independent"])
    return menu
