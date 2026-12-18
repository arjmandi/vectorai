"""Strong per-coordinate and one-policy frontiers using paired whole-book draws."""

from dataclasses import dataclass

import numpy as np

from .azalea_compare import DRAWS, weights
from .guten import check
from .marigold import CONDITIONS
from .marigold_focus import OPTIONS
from .marigold_select import SHAPE, TARGETS, keys, option_sets

SEED = 801731
WIDTHS = (48, 112, 224, "mean", "fixed_mean")


@dataclass
class Panel:
    names: list
    values: np.ndarray
    metrics: tuple

    def audit(self):
        check(self.values.shape == (60, len(self.names), 3, len(self.metrics)))
        check(len(set(self.names)) == len(self.names))
        check((self.values >= 0).all() and (self.values <= 30 + 1e-10).all())
        return self


@dataclass
class Maxima:
    scores: np.ndarray
    best: np.ndarray
    sizes: np.ndarray

    @classmethod
    def empty(cls, n):
        return cls(np.full((n, 4, 3), -np.inf), np.full((4, 3), "", object), np.zeros(3, "i"))

    def merge(self, other):
        self.best = np.where(other.scores[0] > self.scores[0], other.best, self.best)
        np.maximum(self.scores, other.scores, out=self.scores)
        self.sizes += other.sizes

    def approx(self):
        s = self.scores
        return np.concatenate([s[:, :3], s[:, :3].mean(1, keepdims=True), s[:, 3:]], axis=1)


def extreme(w, panel, masks, chunk=32):
    """Each entry is evaluated once per draw even when it enters multiple comparison sets."""
    z = panel.audit().values
    check((w[0] == 1).all() and all(v.shape == (z.shape[1],) and v.any() for v in masks.values()))
    out = {k: Maxima.empty(len(w)) for k in masks}
    key = np.packbits(np.column_stack(list(masks.values())), axis=1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    for code in np.unique(inv):
        idx = np.flatnonzero(inv == code)
        members = [k for k, m in masks.items() if m[idx[0]]]
        if not members:
            continue
        hi = Maxima.empty(len(w))
        values = np.full((len(w), 4, len(panel.metrics)), -np.inf)
        d = len(panel.metrics)
        for start in range(0, len(idx), chunk):
            use = idx[start : start + chunk]
            y = (w @ z[:, use].reshape(len(z), -1)).reshape(len(w), len(use), 3, d)
            np.maximum(values[:, :3], y.max(1), out=values[:, :3])
            np.maximum(values[:, 3], y.mean(2).max(1), out=values[:, 3])
        total = z[:, idx].sum(0)
        combined = np.concatenate([total, total.mean(1, keepdims=True)], axis=1)
        check(np.allclose(values[0], combined.max(0)))
        for j, k in enumerate(panel.metrics):
            hi.scores[:, :, k] = values[:, :, j]
            hi.best[:, k] = [panel.names[idx[t]] for t in combined[:, :, j].argmax(0)]
            hi.sizes[k] = len(idx)
        for k in members:
            out[k].merge(hi)
    return out


def combine(*terms):
    out = Maxima.empty(len(terms[0].scores))
    for t in terms:
        out.merge(t)
    return out


def comparison(subject, v, w, maxima, group):
    x = (w @ v.reshape(len(v), -1)).reshape(len(w), 3, 3)
    y = x.mean(1, keepdims=True)
    mine = np.concatenate([x, y, y], 1)
    other = maxima.approx()
    rows = []
    scale = 100 / 1800
    for j, key in enumerate(TARGETS):
        if not maxima.sizes[j]:
            continue
        delta = scale * (mine[:, :, j] - other[:, :, j])
        ci = np.quantile(
            delta[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4, 0.025 / 12, 1 - 0.025 / 12], axis=0
        )
        for h, width in enumerate(WIDTHS):
            rows.append(
                dict(
                    subject=subject,
                    against=group,
                    controls=maxima.sizes[j],
                    metric=key,
                    width=width,
                    n=1800,
                    leader="varies" if h == 3 else maxima.best[min(h, 3), j],
                    mine=scale * mine[0, h, j],
                    rival=scale * other[0, h, j],
                    delta=delta[0, h],
                    lo=ci[0, h],
                    hi=ci[1, h],
                    sim_lo=ci[2, h],
                    sim_hi=ci[3, h],
                    joint_lo=ci[4, h],
                    joint_hi=ci[5, h],
                    draws=len(w) - 1,
                    seed=SEED,
                )
            )
    return rows


def compare(t, chosen, literal, generated, evidence):
    names = t["names"].tolist()
    new = Panel(keys(names), t["bookscores"].reshape(60, -1, 3, 3), (0, 1, 2))
    w = weights(60, DRAWS, SEED)
    constants = option_sets(names)
    controls = constants["control"]
    ids = np.arange(len(new.names))
    direct = constants["ordered"] & ~constants["paid"] & controls
    targets = {r["group"]: int(r["index"]) for r in chosen}
    i = targets["transport"]
    m, k, z = np.unravel_index(i, SHAPE)
    check(m == 4 and (k < 3 or k == 8) and direct.any())
    flags = {
        "other": (ids != i),
        "direct": controls,
        "direct_nested": direct,
        "same_position_rule": controls & (constants["view"] == z) & (constants["form"] == k),
        "independent": controls & ~constants["ordered"],
        "paid": constants["paid"],
        "strongest_no_reply": (~constants["paid"]) & (ids != i),
    }
    for j, tag in enumerate(CONDITIONS[:-1]):
        flags[tag] = constants["method"] == j
        flags["picked_" + tag] = ids == targets[tag]
        flags["same_" + tag] = ids == np.ravel_multi_index((j, k, z), SHAPE)
    for j, tag in enumerate(OPTIONS):
        if j != k:
            flags["same_" + tag] = ids == np.ravel_multi_index((m, j, z), SHAPE)
    rivals = extreme(w, new, flags)
    for name, p in (("literals", literal), ("generated", generated)):
        rivals[name] = extreme(w, p, {name: np.ones(len(p.names), bool)})[name]
    historical = np.array([not k.endswith(".unprotected") for k in evidence.names])
    earlier = extreme(
        w, evidence, {"quotes": historical, "unguarded": np.ones(len(historical), bool)}
    )
    rivals.update(earlier)
    rivals["previous"] = combine(rivals["literals"], rivals["generated"], rivals["quotes"])
    rivals["combined"] = combine(rivals["direct"], rivals["previous"])
    rivals["all"] = combine(rivals["other"], rivals["previous"])
    rivals["sensitivity"] = combine(rivals["all"], rivals["unguarded"])
    rows = []
    for group, idx in targets.items():
        labels = list(rivals) if group == "transport" else ("previous", "combined")
        for r in labels:
            rows.extend(comparison(new.names[idx], new.values[:, idx], w, rivals[r], r))
    return rows
