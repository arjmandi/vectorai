"""Paired changes between successive operations. No selection by the final scores."""

import numpy as np

from .book_roots import check
from .book_roots_direct import ADDED, ORIGINAL, STEPS
from .book_roots_grade import LEVELS, align, cuts, join
from .book_roots_report import group_by_title, weights
from .novel_control_data import CAPS


def connect(old, new):
    align(old, new)
    check(list(new["labels"]) == list(ORIGINAL + ADDED))
    extra = {}
    for k, data in new.items():
        if k == "labels":
            extra[k] = data[len(ORIGINAL) :]
        elif k in ("hits", "top", "used", "count"):
            for j, name in enumerate(ORIGINAL):
                i = list(old["labels"]).index(name)
                check(np.array_equal(old[k][:, i], data[:, j]))
            extra[k] = data[:, len(ORIGINAL) :]
        else:
            extra[k] = data
    return join(old, extra)


def describe(existing, direct):
    p = connect(existing, direct)
    idx = list(p["labels"])
    new = [idx.index(x) for k, x, y in STEPS]
    prev = [idx.index(y) for k, x, y in STEPS]
    cut = p["top"]
    changed = np.any(cut[:, new] != cut[:, prev], axis=2)
    all_rows = []
    all_effects = []
    check((p["hits"] <= p["required"][:, None, None]).all() and len(set(idx)) == len(idx))
    for part, mask in cuts(p).items():
        n = int(mask.sum())
        labels, owner, sizes, w = weights(p["book"][mask])
        anyhit = p["hits"][mask] > 0
        complete = p["hits"][mask] == p["required"][mask, None, None]
        rates = np.stack([anyhit, complete], axis=2)
        macro = group_by_title(rates, owner, sizes).mean(0) * 100
        for arm in sorted(set(new + prev)):
            for j, k in enumerate(LEVELS):
                all_rows.append(
                    dict(
                        part=part,
                        n=n,
                        books=len(labels),
                        name=idx[arm],
                        cap=k,
                        avg_words=p["used"][mask, arm, j].mean(),
                        any_count=anyhit[:, arm, j].sum(),
                        all_count=complete[:, arm, j].sum(),
                        any_pct=macro[arm, 0, j],
                        all_pct=macro[arm, 1, j],
                    )
                )
        # One family within each population. Both endpoints and all contrasts enter the radius.
        z = np.stack([anyhit[:, :, 1], complete[:, :, 2]], axis=2)
        delta = z[:, new].astype(int) - z[:, prev]
        samples = w @ group_by_title(delta.reshape(n, -1), owner, sizes) * 100
        samples = samples.reshape(len(w), len(STEPS), 2)
        effect = samples[0]
        lo, hi = np.percentile(samples[1:], [2.5, 97.5], axis=0)
        radius = np.percentile(abs(samples[1:] - effect).max((1, 2)), 95)
        for col, (step, after, before) in enumerate(STEPS):
            for j, target in enumerate(("any3", "all8")):
                diff = delta[:, col, j]
                all_effects.append(
                    dict(
                        part=part,
                        n=n,
                        books=len(labels),
                        target=target,
                        step=step,
                        before=before,
                        after=after,
                        changed_top3=changed[mask, col].sum(),
                        kept=(z[:, new[col], j] & z[:, prev[col], j]).sum(),
                        won=(diff > 0).sum(),
                        lost=(diff < 0).sum(),
                        before_count=z[:, prev[col], j].sum(),
                        after_count=z[:, new[col], j].sum(),
                        pooled_delta_pp=diff.mean() * 100,
                        delta_pp=effect[col, j],
                        lower=lo[col, j],
                        upper=hi[col, j],
                        family_lower=effect[col, j] - radius,
                        family_upper=effect[col, j] + radius,
                    )
                )
    return all_rows, all_effects


def tie_effect(data):
    out = []
    assert len(data["book"]) == int((data["book"] == 33).sum())
    for name in ("ranks", *CAPS):
        for i, k in enumerate(data[name + "_labels"]):
            caps = LEVELS if name == "ranks" else CAPS[name]
            for j, cap in enumerate(caps):
                a, b = data[name + "_hits"][:, :, i, j]
                ua, ub = data[name + "_used"][:, :, i, j]
                need = data["required"]
                out.append(
                    dict(
                        book=33,
                        part=name,
                        method=k,
                        cap=cap,
                        n=len(need),
                        different_sources=data[name + "_changed"][i, j],
                        different_words=(ua != ub).sum(),
                        changed_hits=(a != b).sum(),
                        changed_any=((a > 0) != (b > 0)).sum(),
                        changed_all=((a == need) != (b == need)).sum(),
                        keep_any=(a > 0).sum(),
                        alternate_any=(b > 0).sum(),
                        keep_all=(a == need).sum(),
                        alternate_all=(b == need).sum(),
                    )
                )
    return out
