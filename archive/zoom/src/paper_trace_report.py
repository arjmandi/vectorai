"""Paper-paired effects, solving controls and external-model sensitivity."""

import csv

import numpy as np

from .paper_trace import DIRECT, HOME, LABELS, LEVELS, METHODS, PROMPTS, need

REPS = 10000
PANELS = ("main", "transfer", "primary96")
OUTPUTS = ("macro", *LEVELS)
GENERATED = PANELS[-1]


def draw(x, seed, reps=REPS):
    """One draw of n papers shared across all systems and widths."""
    n = len(x)
    rng = np.random.default_rng(seed)
    need(n > 0 and x.ndim == 3 and x.shape[-1] == 3)
    flat = np.asarray(x, dtype=float).reshape(n, -1)
    out = np.empty((reps, flat.shape[1]))
    for lo in range(0, reps, 250):
        count = min(reps - lo, 250)
        indices = rng.integers(n, size=(count, n))
        w = np.bincount((indices + np.arange(count)[:, None] * n).ravel(), minlength=count * n)
        out[lo : lo + count] = w.reshape(count, n).astype(float) @ flat / n
    return np.concatenate([flat.mean(0)[None], out]).reshape(reps + 1, -1, 3)


def point(y):
    return np.column_stack((y.mean(-1), y))


def maxerr(y, across):
    """Common radius, allowing correlated endpoints and all indicated controls."""
    dev = abs(y[1:] - y[0])
    return np.quantile(np.max(dev, axis=across), 0.95)


def prior():
    refs = {}
    for fname in ("ladder_test_diff", "triangle_papers"):
        with (HOME / (fname + ".csv")).open() as f:
            for r in csv.DictReader(f):
                if r.get("path", "revised") != "revised" or r["group"] not in PANELS:
                    continue
                method = r["method"].removeprefix("edit_")
                control = r["control"].removeprefix("edit_")
                if method in ("selected", "direct") and control in ("direct", *PROMPTS):
                    k = r["group"], method, control
                    if k in refs:
                        need(r == refs[k])
                    refs[k] = r
    return refs


def intervals(meta, a, b, x, y, pool=None, kind="plain", names=()):
    """Reselect the competitor inside each paired draw.

    For minima of several paired gaps protect the whole family of fixed controls.
    For the widths of a single control chosen by mean include any potential winner
    in the width envelope. The prefix 'family' never pools different cohorts.
    """
    diff = point(x - y)
    low, high = np.quantile(diff[1:], [0.025, 0.975], axis=0)
    if pool is None:
        pool = (x - y)[:, None]
    rad = maxerr(pool, (1, 2))
    macro = maxerr(pool.mean(2), 1)
    first, second = point(x)[0], point(y)[0]
    for j, k in enumerate(OUTPUTS):
        off = macro if j == 0 else rad
        lo, hi = diff[0, j] - off, diff[0, j] + off
        if kind == "fixed" and j > 0:
            lo, hi = pool[0, :, j - 1].min() - off, pool[0, :, j - 1].max() + off
        yield dict(
            **meta,
            method=a,
            control=b,
            pick="|".join(names) if names else b,
            level=k,
            first=first[j],
            second=second[j],
            delta=diff[0, j],
            lo=low[j],
            hi=high[j],
            family_lo=lo,
            family_hi=hi,
            controls=pool.shape[1],
        )


def compared(x, methods, left, targets, meta):
    direct = x[:, [methods.index(k) for k in targets]]
    each = np.argmax(direct[0], axis=0)
    ix = np.argmax(direct.mean(-1), axis=1)
    for k in left:
        u = x[:, methods.index(k)]
        for label in targets:
            yield from intervals(meta, k, label, u, x[:, methods.index(label)])
        pool = u[:, None] - direct
        yield from intervals(
            meta,
            k,
            "best_fixed_prompt" if targets == PROMPTS else "best_fixed",
            u,
            direct[np.arange(len(ix)), ix],
            pool,
            "fixed",
            (targets[ix[0]],),
        )
        yield from intervals(
            meta,
            k,
            "best_prompt_per_width" if targets == PROMPTS else "best_per_width",
            u,
            direct.max(1),
            pool,
            "separate",
            tuple(targets[i] for i in each),
        )


def groups(b):
    yield "main", np.flatnonzero(b["part"] < 4)
    yield "transfer", np.flatnonzero(b["part"] == 4)
    yield "primary96", b["row"]


def changes(a, b):
    for group, i in groups(b):
        for other in METHODS[1:]:
            m = METHODS.index(other)
            addr = b["address"][i, 0] != b["address"][i, m]
            text = b["textid"][i, 0] != b["textid"][i, m]
            score = 100 * (b["rl"][i, 0] - b["rl"][i, m])
            need(np.array_equal(a["pick"][i, 0] != a["pick"][i, m], addr))
            need(not (text & ~addr).any() and not (abs(score[~text]) > 1e-10).any())
            for j, label in enumerate(("path", "replies", *LEVELS)):
                if j == 0:
                    u, v, w = addr.any(1), text.any(1), score.mean(1)
                elif j == 1:
                    u, v, w = addr.ravel(), text.ravel(), score.ravel()
                else:
                    u, v, w = addr[:, j - 2], text[:, j - 2], score[:, j - 2]
                yield dict(
                    group=group,
                    method="selected",
                    control=other,
                    level=label,
                    n=len(w),
                    moved=u.sum(),
                    changed=v.sum(),
                    better=(w > 1e-10).sum(),
                    worse=(w < -1e-10).sum(),
                    tie=(abs(w) <= 1e-10).sum(),
                    gained=w[w > 1e-10].sum() / len(w),
                    lost=-w[w < -1e-10].sum() / len(w),
                    delta=w.mean(),
                    per_change=w[v].mean() if v.any() else 0.0,
                )


def summaries(b):
    old = prior()
    means, paired, earlier, cover, breakdown = [], [], [], [], []
    for h, (group, idx) in enumerate(groups(b)):
        gen = group == GENERATED
        methods = (*METHODS, *PROMPTS) if gen else METHODS
        values = b["rl"][idx]
        if gen:
            values = np.concatenate((values, b["generation"][:, :, :, 1]), axis=1)
        values = values * 100.0
        src = b["source"][idx]
        match, total = b["coverage"][idx].transpose(2, 0, 1)
        frac = match / total
        high = 2 * match >= total
        all_rows = np.ones(len(values), bool)
        subsets = [
            ("all", all_rows),
            *((k, src == m) for m, k in enumerate(LABELS)),
            ("at_least_half", high[:, 1]),
            ("below_half", ~high[:, 1]),
        ]
        for q, (subset, keep) in enumerate(subsets):
            meta = dict(group=group, subset=subset, n=int(keep.sum()), draws=REPS)
            for j, level in enumerate(LEVELS):
                f = frac[keep, j]
                cover.append(
                    dict(
                        **meta,
                        level=level,
                        mean=100 * f.mean() if len(f) else "",
                        exact=(f == 1).sum(),
                        half=high[keep, j].sum(),
                        empty=(f == 0).sum(),
                        tokens=total[keep, j].sum(),
                        matched=match[keep, j].sum(),
                    )
                )
            if not keep.any():
                continue
            scored = values[keep]
            x = draw(scored, 790221 + 100 * h + q)
            lows, highs = np.quantile(x[1:], [0.025, 0.975], axis=0)
            for m, name in enumerate(methods):
                mac = np.quantile(x[1:, m].mean(-1), [0.025, 0.975])
                means.append(
                    dict(
                        **meta,
                        method=name,
                        macro=x[0, m].mean(),
                        macro_lo=mac[0],
                        macro_hi=mac[1],
                        **dict(zip(LEVELS, x[0, m], strict=True)),
                        **{level + "_lo": lows[m, k] for k, level in enumerate(LEVELS)},
                        **{level + "_hi": highs[m, k] for k, level in enumerate(LEVELS)},
                    )
                )
            rows = list(compared(x, methods, ["selected"], DIRECT, meta))
            for k in ("limit", "dense"):
                rows.extend(intervals(meta, "selected", k, x[:, 0], x[:, METHODS.index(k)]))
            if gen:
                rows.extend(
                    compared(x, methods, ["selected", "direct", "similar_avg"], PROMPTS, meta)
                )
                for mid in ("direct", "similar_avg"):
                    for prompt in PROMPTS:
                        y, z, w = x[:, 0], x[:, methods.index(mid)], x[:, methods.index(prompt)]
                        whole, swap, residue = point(y - w), point(y - z), point(z - w)
                        need(np.abs(whole - swap - residue).max() < 1e-11)
                        for j, level in enumerate(OUTPUTS):
                            info = {}
                            for name, d in (
                                ("total", whole),
                                ("solver", swap),
                                ("remaining", residue),
                            ):
                                lo, hi = np.quantile(d[1:, j], [0.025, 0.975])
                                info.update({name: d[0, j], name + "_lo": lo, name + "_hi": hi})
                            breakdown.append(
                                dict(**meta, middle=mid, control=prompt, level=level, **info)
                            )
            if subset == "all":
                for r in rows:
                    k = group, r["method"], r["control"]
                    if k not in old:
                        continue
                    v = old[k]
                    level = r["level"]
                    need(int(v["n"]) == len(idx) and int(v["draws"]) == 5000)
                    need(abs(float(v[level]) * 100 - r["delta"]) < 1e-10, k)
                    earlier.append(
                        dict(
                            group=group,
                            n=len(idx),
                            method=k[1],
                            control=k[2],
                            level=level,
                            draws=5000,
                            previous=100 * float(v[level]),
                            lo=100 * float(v[level + "_lo"]),
                            hi=100 * float(v[level + "_hi"]),
                            now=r["delta"],
                            resamples=REPS,
                            new_lo=r["lo"],
                            new_hi=r["hi"],
                        )
                    )
            paired.extend(rows)
    needed = {(g, "selected", "direct") for g in PANELS[:2]} | {
        ("primary96", k, p) for k in ("selected", "direct") for p in PROMPTS
    }
    need(needed.issubset({(r["group"], r["method"], r["control"]) for r in earlier}))
    need(len(earlier) == 4 * len(old), len(old), len(earlier))
    return dict(earlier=earlier, means=means, paired=paired, copy=cover, breakdown=breakdown)


def between(b):
    """Differences of paired middle-level margins across disjoint strata."""
    group = b["row"]
    match, total = b["coverage"][group, 1].T
    source = b["source"][group]
    x = 100 * np.concatenate([b["rl"][group], b["generation"][:, :, :, 1]], axis=1)
    names = (*METHODS, *PROMPTS)
    for j, (cond, first, second) in enumerate(
        (
            (source == 0, LABELS[0], LABELS[1]),
            (2 * match >= total, "at_least_half", "below_half"),
        )
    ):
        if not cond.any() or cond.all():
            continue
        a = draw(x[cond], 770664 + 2 * j)
        z = draw(x[~cond], 770665 + 2 * j)
        for k in ("selected", "direct", "similar_avg"):
            for p in PROMPTS:
                i, m = names.index(k), names.index(p)
                u, v = (q[:, i, 1] - q[:, m, 1] for q in (a, z))
                d = u - v
                lo, hi = np.quantile(d[1:], [0.025, 0.975])
                yield dict(
                    method=k,
                    control=p,
                    first=first,
                    n_first=cond.sum(),
                    second=second,
                    n_second=(~cond).sum(),
                    first_gap=u[0],
                    second_gap=v[0],
                    delta=d[0],
                    lo=lo,
                    hi=hi,
                    draws=REPS,
                )
