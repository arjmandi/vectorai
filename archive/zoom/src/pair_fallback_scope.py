"""Observed common fixed-policy witnesses and simultaneous threshold diagnostics."""

from fractions import Fraction

import numpy as np

from .pair_fallback import POLICY, read
from .pair_fallback_report import ENDS, MEASURES, peak, required, transform, weights
from .pair_release import RELEASE, REPS, require

STRICT = "gate_5_safe"
GAP = "gap_5_safe"
QUANTITIES = ("exact", "set_f1", "hard_exact", "hard_set_f1")


def totals(y, off):
    """Integer numerators in matching units across the continuum."""
    z = 2 * transform(y)
    return np.concatenate([z.sum(0), z[off].sum(0)], axis=-1).astype(np.int64)


def witnesses(group, labels, off, events, options):
    """At observed point certify a common fixed policy for each joint floor."""
    n = len(labels)
    scale = [2 * n, 2 * n, 2 * int(off.sum()), 2 * int(off.sum())]
    require(min(scale) > 0)
    all_scores = [totals(labels[:, 0], off)]
    if len(events):
        k, t, old, new = events.T
        step = 2 * (transform(labels[t, new]) - transform(labels[t, old]))
        delta = np.concatenate((step, step * off[t, None]), axis=1).astype(np.int64)
        at = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
        all_scores.extend(all_scores[0] + np.cumsum(np.add.reduceat(delta, at, axis=0), axis=0))
    for end, reference in options.items():
        f = totals(reference, off)
        gaps = [
            [Fraction(int(v), den) for v, den in zip(f - row, scale, strict=True)]
            for row in all_scores
        ]
        for protected in (False, True):
            d = 4 if protected else 2
            # The minmax need not equal the maxmin. Only certify equality
            # when a single cheap policy actually attains the relaxation.
            bounds = [min(v[j] for v in gaps) for j in range(d)]
            binding = max(bounds)
            index = min(range(len(gaps)), key=lambda i: max(gaps[i][:d]))
            require(max(gaps[index][:d]) == binding)
            for tol in (0, 1):
                allowed = Fraction(tol, 100)
                p = Fraction(0) if binding <= allowed else 1 - allowed / binding
                finalgaps = [(1 - p) * v for v in gaps[index][:d]]
                require(min(p, 1 - p) >= 0 and max(finalgaps) <= allowed)
                yield dict(
                    group=group,
                    final=end,
                    n=n,
                    hard=int(off.sum()),
                    protect=int(protected),
                    tolerance_pp=tol,
                    cheap_index=index,
                    binding=QUANTITIES[bounds.index(binding)],
                    gap=str(binding),
                    fraction=str(p),
                    work=float(p),
                    max_loss=str(max(finalgaps)),
                )


def bound_gain(best, ref, calls):
    """The rival can spend less on the last decision if the cheap method wins."""
    return best[:, None, :] + np.maximum(0, ref - best)[:, None, :] * calls[..., None]


def confidence(data, axes):
    require(data.shape[0] == REPS + 1)
    point = data[0]
    q = np.quantile(np.max(np.abs(data[1:] - point), axis=axes), 0.95)
    return point - q, point + q


def point(meta, active, hard, early, buy, delegated, x, ref):
    change = transform(x) - transform(ref)
    loss = change < 0
    return dict(
        **meta,
        n=len(x),
        active=int(active.sum()),
        hard=int(hard.sum()),
        early=int(early.sum()),
        small=int(buy.sum()),
        delegated=int(delegated.sum()),
        lost_exact=int(loss[:, 0].sum()),
        lost_f1=int(loss[:, 1].sum()),
        lost_hard_exact=int(loss[hard, 0].sum()),
        lost_hard_f1=int(loss[hard, 1].sum()),
        correct=int((x == 2).sum()),
        f1=float(50 * x.mean()),
        hard_correct=int((x[hard] == 2).sum()),
        em_gain=float(100 * change[:, 0].mean()),
        f1_gain=float(100 * change[:, 1].mean()),
        em_hard_gain=float(100 * change[hard, 0].mean()),
        f1_hard_gain=float(100 * change[hard, 1].mean()),
    )


def terms(base, active, buy, delegated):
    """Assume constant marginal stage prices and a zero-cost lexical pass."""
    full = int(active.sum())
    counts = delegated.sum(1)
    fees = buy.sum(1)
    a = POLICY.index(STRICT)
    b = POLICY.index(GAP)
    low = int(counts.argmin())
    require(fees[a] > fees[b] and counts[a] < counts[b])
    return dict(
        **base,
        nontrivial=full,
        least=int(counts[low]),
        first=POLICY[low],
        best_ratio=full / counts[low],
        possible=int(2 * counts[low] <= full),
        conservative=int(counts[a]),
        small=int(fees[a]),
        gap=int(counts[b]),
        gap_small=int(fees[b]),
        price_for_twice=(full / 2 - counts[a]) / fees[a],
        price_for_tie=(counts[b] - counts[a]) / (fees[a] - fees[b]),
    )


def data(group, d, a, labels):
    width, choice, stage, events = read(group, d, "width pick stage events")
    active = width != 1
    hard = a[group + "_initial"] < 2
    require(hard.any() and np.all(active[hard]))
    bought = (stage >= 2) & np.array([not k.startswith("first_") for k in POLICY])[:, None]
    delegate = stage == 3
    require((delegate.sum(1) > 0).all())
    old = a[group + "_correct"]
    options = {RELEASE: old[-1], "beam2": old[list(a["methods"]).index("beam2")]}
    chosen = labels[np.arange(len(width)), choice]
    include = ~delegate & active[None, :]
    outputs = {k: np.where(delegate, v, chosen) for k, v in options.items()}
    cost = terms(dict(group=group, n=len(width)), active, bought, delegate)
    witnesses_table = list(witnesses(group, labels, hard, events, options))
    observations = []
    for end in ENDS:
        for i, k in enumerate(POLICY):
            info = dict(group=group, rule=k, final=end)
            observations.append(
                point(
                    info,
                    active,
                    hard,
                    include[i],
                    bought[i],
                    delegate[i],
                    outputs[end][i],
                    options[end],
                )
            )
    return cost, witnesses_table, observations, (events, active, hard, delegate, options, outputs)


def sample(group, cluster, labels, raw):
    events, active, hard, delegate, options, outputs = raw
    n = len(labels)
    marks = transform(labels)
    # Reserve index zero of each matrix for the final reader alone.
    stacks = [transform(np.column_stack((options[end], outputs[end].T))) for end in ENDS]
    targets = np.stack(stacks, axis=1).reshape(n, -1)
    work = delegate.T.astype(float)
    ceiling = marks.max(1)
    records = []
    for w in weights(cluster, 93810 if group == "test" else 47413):
        nt = w.sum(1)
        h = w * hard
        nh = h.sum(1)
        paid = w @ work / (w @ active.astype(float))[:, None]
        require((paid > 0).all() and (paid <= 1).all() and (nh > 0).all())
        free = peak(w, events, marks)[0] / nt[:, None]
        rare = h @ ceiling / nh[:, None]
        qm = w @ targets / nt[:, None]
        qt = h @ targets / nh[:, None]
        records.append((qm, qt, free, rare, paid))
    qm, qt, free, rare, paid = [np.concatenate(v) for v in zip(*records, strict=True)]
    shape = (REPS + 1, len(ENDS), len(POLICY) + 1, 2)
    return qm.reshape(shape), qt.reshape(shape), free, rare, paid


def simultaneous(group, samples):
    qm, qt, free, rare, paid = samples
    ratio = 1 / paid
    low, high = confidence(ratio, 1)
    angles, counts = [], []
    for h, end in enumerate(ENDS):
        ref = qm[:, h, 0]
        hard = qt[:, h, 0]
        us = qm[:, h, 1:]
        tail = qt[:, h, 1:]
        gain = 100 * (us - bound_gain(free, ref, paid))
        left, right = confidence(gain, (1, 2))
        good = gain.min(axis=2) > 1e-10
        for j, k in enumerate(POLICY):
            for m, name in enumerate(MEASURES):
                angles.append(
                    dict(
                        group=group,
                        final=end,
                        rule=k,
                        metric=name,
                        ratio=ratio[0, j],
                        simultaneous_low=low[j],
                        simultaneous_high=high[j],
                        gain=gain[0, j, m],
                        lower=left[j, m],
                        upper=right[j, m],
                        draws=REPS,
                        positive_draws=good[1:, j].sum(),
                    )
                )
        dx = (us - ref[:, None, :]).min(2)
        dh = (tail - hard[:, None, :]).min(2)
        for t in (0, 1):
            allowed = t / 100
            for protect in (0, 1):
                q = dx >= -allowed - 1e-13
                floor = required(free, ref, allowed)
                if protect:
                    q &= dh >= -allowed - 1e-13
                    floor = np.maximum(floor, required(rare, hard, allowed))
                twice = floor[:, None] >= 2 * paid - 1e-12
                success = good & q & twice
                for j, k in enumerate(POLICY):
                    counts.append(
                        dict(
                            group=group,
                            final=end,
                            rule=k,
                            protect=protect,
                            tolerance_pp=t,
                            floor=floor[0],
                            ratio=ratio[0, j] * floor[0],
                            eligible=int(q[0, j]),
                            twice=int(twice[0, j]),
                            positive=int(good[0, j]),
                            passes=int(success[0, j]),
                            qualify_draws=q[1:, j].sum(),
                            twice_draws=twice[1:, j].sum(),
                            joint_draws=success[1:, j].sum(),
                            draws=REPS,
                        )
                    )
    return angles, counts
