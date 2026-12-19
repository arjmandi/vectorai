"""Condition on paid title responses. Retain the joint size and direction of donor revisions."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .discount_curve import discounts
from .forum_zoom import menu, observations
from .native import extension

NEAR = (32, 128)
DIRECT = ("ridge", "boost")
SIMPLE = ("max", "gap", "peer")
LEARNED = ("original", "transfer", "average", "blind")
CHOICES = (
    ["pooled", *DIRECT]
    + [f"{a}_{b}" for a in SIMPLE for b in (1, 4)]
    + [f"{a}_{b}" for a in LEARNED for b in NEAR]
)


def transfer(title, ids, delta, weight, neighbors, sizes=NEAR):
    d = title.shape[1]
    actions = np.array([(a.count, round(4 * a.scale), int(a.mix)) for a in menu(d)], "i")
    return extension("discount_moves").forecast(
        title, ids, delta, weight, neighbors, discounts(min(10, d)), actions, np.array(sizes, "i")
    )


def nearest(x, bank, k):
    if (
        k > len(bank)
        or k <= 0
        or x.shape[1] != bank.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(bank).all()
    ):
        raise ValueError("Check donor bank")
    # Euclidean distance after standardizing on the fitting population only.
    scale = bank.std(axis=0).clip(min=0.15)
    dist = cdist(x / scale, bank / scale, metric="sqeuclidean")
    return np.argsort(dist, axis=1, kind="stable")[:, :k].astype("i")


def weights(gain, d):
    acts = menu(d)
    current = [(0.0, False)]
    for a in acts:
        if a.count and (a.scale, a.mix) not in current:
            current.append((a.scale, a.mix))
    score = []
    for scale, mix in current[1:]:
        data = []
        for k in sorted({a.count for a in acts if a.count > 0}):
            for idx, a in enumerate(acts):
                if a.count == k and a.scale == scale and a.mix == (mix and k < d):
                    data.append(gain[:, idx].mean())
                    break
            else:
                data.append(0.0)  # a forced one-item prefix cannot change rank
        score.append(np.mean(data))
    return current[1 + int(np.argmax(score))]


@dataclass
class Simple:
    scale: float
    mix: bool

    def forecast(self, paid, key, beta):
        n, d = paid.title.shape
        top = paid.title[:, 0]
        if key == "max":
            h = 1 / (1 + np.exp(np.clip(top - 9.0, -100, 100)))
        elif key == "gap":
            h = 1 / (1 + top - paid.title[:, 1])
        elif key == "peer":
            ref = np.sort(top)
            lower = np.searchsorted(ref, top)
            upper = np.searchsorted(ref, top, side="right")
            h = (n + 0.5 - 0.5 * (lower + upper)) / (n + 1)
        else:
            raise ValueError("Check schedule")
        m = menu(d)
        values = np.full((n, len(m)), -1.0)
        values[:, 0] = 0
        for j, ac in enumerate(m):
            if ac.scale == self.scale and ac.mix == (self.mix and ac.count < d):
                values[:, j] = h**beta * np.log1p(ac.count)
        return values


class Estimate:
    """All fitting data live on other domains. The test query supplies only its Seen record."""

    def __init__(self, data):
        from catboost import CatBoostRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.samples = data
        self.x = observations(data.seen)
        self.blind = observations(data.seen, False)
        self.pooled = data.gain.mean(0)
        self.use = np.ptp(data.gain, axis=0) > 0
        self.direct = make_pipeline(StandardScaler(), Ridge(alpha=256.0))
        self.direct.fit(self.x, data.gain)
        self.tree = CatBoostRegressor(
            iterations=72,
            depth=4,
            learning_rate=0.07,
            loss_function="MultiRMSE",
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
            random_seed=3424,
            l2_leaf_reg=6,
        )
        if self.use.any():
            self.tree.fit(self.x, data.gain[:, self.use])
        self.simple = Simple(*weights(data.gain, data.seen.title.shape[1]))

    def predictions(self, paid, keys):
        wanted = set(keys)
        n = len(paid.title)
        result = {}
        if "pooled" in wanted:
            result["pooled"] = np.broadcast_to(self.pooled, (n, len(self.pooled)))
        x = (
            observations(paid)
            if set(DIRECT) & wanted or any(k.split("_")[0] in LEARNED[:-1] for k in wanted)
            else None
        )
        if "ridge" in wanted:
            result["ridge"] = self.direct.predict(x)
        if "boost" in wanted:
            out = np.broadcast_to(self.pooled, (n, len(self.pooled))).copy()
            if self.use.any():
                out[:, self.use] = self.tree.predict(x).reshape(n, -1)
            result["boost"] = out
        for key in wanted:
            a = key.split("_")
            if a[0] in SIMPLE:
                result[key] = self.simple.forecast(paid, a[0], int(a[1]))
        s = self.samples
        for control in (False, True):
            subset = ("blind",) if control else LEARNED[:-1]
            sizes = [k for k in NEAR if any(f"{name}_{k}" in wanted for name in subset)]
            if not sizes:
                continue
            bank = self.blind if control else self.x
            probe = observations(paid, False) if control else x
            neighbors = nearest(probe, bank, max(sizes))
            need = not control and any(k.startswith(("transfer_", "average_")) for k in wanted)
            if need:
                changes = transfer(paid.title, paid.ids, s.delta, s.weight, neighbors, sizes)
            for i, k in enumerate(sizes):
                if control or (f"original_{k}" in wanted or f"average_{k}" in wanted):
                    ref = s.gain[neighbors[:, :k]].mean(1)
                    result[("blind_" if control else "original_") + str(k)] = ref
                if need:
                    result[f"transfer_{k}"] = changes[:, i]
                    if f"average_{k}" in wanted:
                        result[f"average_{k}"] = 0.5 * (changes[:, i] + ref)
        return {key: result[key] for key in keys}
