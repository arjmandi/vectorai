"""Compact paired frontier across 16,272 highlight rules plus prior generated replies."""

import numpy as np

from .azalea_compare import DRAWS, weights
from .dill import PRIMARY, TAGS
from .dill_grade import METRICS, MODES
from .guten import check
from .thyme import FORMER

SEED = 820156
WIDTHS = (48, 112, 224, "mean", "fixed_mean")


def indexed(names, ordered, prior):
    z = len(TAGS)
    m = len(MODES)
    n = len(names)
    p = names.index(FORMER)
    item = p * m + PRIMARY
    labels = [name + "_" + k for name in names for k in MODES] + list(prior)
    keys = np.arange(len(labels))
    d, h = np.divmod(keys, m)
    old = keys >= m * n
    focus = (~old) & (h < z)
    legal = focus & np.repeat(ordered, m).take(np.minimum(keys, m * n - 1))
    path = np.array(["paths_" in v for v in MODES])[h] & focus
    daily = (~path) & focus
    same = (d == p) & focus
    plain = (h % 36 < 24) & focus
    mask = {
        "former_raw": keys == item - 1,
        "former_local": keys == p * m + TAGS.index("cue_local_novel"),
        "former_generated": keys == m * n + list(prior).index(FORMER),
        "former_direct": same & daily,
        "former_screen": keys == p * m + z,
        "former_sentences": keys == item + 36,
        "literal_only": plain,
        "generated": old,
        "full_screens": (~old) & (~focus),
        "nested_direct": legal & daily,
        "direct": daily,
        "independent_direct": daily & (~legal),
        "direct_or_generated": daily | old,
        "every_other": (keys != item) & (focus | old),
    }
    check(ordered[p] and len(labels) == len(set(labels)))
    check(all(k.any() and not k[item] for k in mask.values()))
    return item, labels, mask


def paired_extremes(y, w, masks, block=64):
    """Both the per-level optimum and one policy for all three levels, per draw."""
    check(y.shape[0] == w.shape[1] and y.shape[2:] == (3, 2))
    ans = {k: np.full((len(w), 4, 2), -np.inf) for k in masks}
    # Partition methods by the list of comparisons in which they participate.
    key = np.packbits(np.column_stack(list(masks.values())), axis=1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    for code in np.unique(inv):
        idx = np.flatnonzero(inv == code)
        members = [k for k, m in masks.items() if m[idx[0]]]
        if not members:
            continue
        hi = np.full((len(w), 4, 2), -np.inf)
        for start in range(0, len(idx), block):
            use = idx[start : start + block]
            t = (w @ y[:, use].reshape(len(y), -1)).reshape(len(w), len(use), 3, 2)
            np.maximum(hi[:, :3], t.max(1), out=hi[:, :3])
            np.maximum(hi[:, 3], t.mean(2).max(1), out=hi[:, 3])
        for k in members:
            np.maximum(ans[k], hi, out=ans[k])
    check(all(np.isfinite(v).all() for v in ans.values()))
    return ans


def limits(y, labels, item, masks):
    w = weights(len(y), DRAWS, SEED)
    scored = paired_extremes(y, w, masks)
    raw = (w @ y[:, item].reshape(len(y), 6)).reshape(-1, 3, 2)
    mine = np.concatenate([raw, raw.mean(1, keepdims=True), raw.mean(1, keepdims=True)], axis=1)
    total = y.sum(0)
    factor = 100 / (30 * len(y))
    rows = []
    for group, top in scored.items():
        rival = np.concatenate([top[:, :3], top[:, :3].mean(1, keepdims=True), top[:, 3:]], axis=1)
        available = np.flatnonzero(masks[group])
        bag = total[available]
        check(
            np.allclose(bag.max(0), rival[0, :3]) and np.allclose(bag.mean(1).max(0), rival[0, 4])
        )
        delta = (mine - rival) * factor
        limit = np.quantile(delta[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
        for j, k in enumerate(WIDTHS):
            for d, metric in enumerate(METRICS[:2]):
                if j == 3:
                    label = "varies"
                else:
                    point = bag[:, j, d] if j < 3 else bag[:, :, d].mean(1)
                    label = labels[available[np.argmax(point)]]
                rows.append(
                    dict(
                        against=group,
                        controls=len(bag),
                        metric=metric,
                        width=k,
                        n=30 * len(y),
                        leader=label,
                        mine=mine[0, j, d] * factor,
                        rival=rival[0, j, d] * factor,
                        delta=delta[0, j, d],
                        lo=limit[0, j, d],
                        hi=limit[1, j, d],
                        sim_lo=limit[2, j, d],
                        sim_hi=limit[3, j, d],
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return rows
