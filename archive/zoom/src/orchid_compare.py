"""Reselect the most demanding comparison in each paired article resample."""

import numpy as np

from .orchid import ensure
from .orchid_model import NO_SLOPE

DRAWS = 10000
SEED = 785189
LEVELS = ("short", "medium", "long", "average", "fixed_mean")


def distribution(values, seed=SEED, draws=DRAWS):
    x = np.asarray(values, dtype=float)
    ensure(
        x.ndim == 3
        and x.shape[2] == 3
        and x.shape[0] >= 2
        and np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= 1).all()
        and draws >= 2000
    )
    n, m, _ = x.shape
    out = np.empty((draws + 1, m, 3))
    out[0] = x.mean(0)
    rng = np.random.default_rng(seed)
    v = x.reshape(n, -1)
    for i in range(1, len(out), 500):
        stop = min(len(out), i + 500)
        w = rng.multinomial(n, np.full(n, 1 / n), size=stop - i)
        out[i:stop] = (w @ v / n).reshape(-1, m, 3)
    return 100 * out


def references(policies, prior):
    direct = [k for k, t in policies.items() if t.kind in NO_SLOPE]
    usual = direct + list(prior)
    free = [k for k in policies if k.endswith("_free")]
    nested = [k for k in usual if not k.endswith("_free")]
    # All selected ablations and mean-optimized readers remain in the comparison.
    return dict(
        direct=usual,
        nested=nested,
        old=list(prior),
        ordinary=direct,
        all_free=list(dict.fromkeys(usual + free)),
        **{
            k: [k]
            for k in (
                "leader",
                "old_mean",
                "context_match",
                "preference_match",
                "attention_match",
                "tangent_match",
                "finite_match",
                "shuffled_match",
                "selected_free",
            )
        },
    )


def columns(dist):
    envelope = dist.max(1)
    return np.column_stack((envelope, envelope.mean(1), dist.mean(2).max(1)))


def contrasts(panel, n, dist, labels, sets, seed):
    ensure(len(labels) == len(set(labels)) == dist.shape[1])
    out = []
    for base, rivals in sets.items():
        subjects = ["selected"]
        if base == "tangent_match":
            subjects += ["finite_match"]
        if base == "context_match":
            subjects += ["preference_match"]
        if base == "preference_match":
            subjects += ["attention_match"]
        if base == "attention_match":
            subjects += ["tangent_match", "finite_match"]
        if base == "old":
            subjects += ["leader", "old_mean", "attention", "preference"]
        if base == "shuffled_match":
            subjects += ["finite_match"]
        arr = dist[:, [labels.index(k) for k in rivals]]
        other = columns(arr)
        winner = [rivals[j] for j in arr[0].argmax(0)] + ["varies", rivals[arr[0].mean(1).argmax()]]
        for subj in subjects:
            own = columns(dist[:, [labels.index(subj)]])
            diff = own - other
            q = np.quantile(diff[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
            for i, lev in enumerate(LEVELS):
                out.append(
                    dict(
                        panel=panel,
                        n=n,
                        subject=subj,
                        against=base,
                        controls=len(rivals),
                        level=lev,
                        best=winner[i],
                        mine=own[0, i],
                        rival=other[0, i],
                        delta=diff[0, i],
                        lo=q[0, i],
                        hi=q[1, i],
                        sim_lo=q[2, i],
                        sim_hi=q[3, i],
                        positive=int((diff[1:, i] > 0).sum()),
                        draws=len(dist) - 1,
                        seed=seed,
                    )
                )
    return out
