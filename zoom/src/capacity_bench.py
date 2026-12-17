"""Reconstruct the stronger fixed competition. Recompute the client mix within each draw."""

from dataclasses import dataclass

import numpy as np

from .accord_bench import ALL as EARLIER
from .beacon import require
from .beacon_stats import QUALITY, envelope, interval, transforms
from .capacity import CONTROL, STUDIES, TRIALS
from .capacity_grade import DEPTH, fixed_columns
from .channel import unpack_policy
from .menu_bound import SCALE, Problem, check
from .verdict_policy import COLLECTIONS
from .yardstick_grade import exact_score

ALL = EARLIER + tuple(CONTROL)
MEASURES = ("reads", "f1", "source", "late", "hard", *QUALITY)


def verify(panel, previous, proof, task, record, labels):
    name = panel.name
    require(
        name == proof["panel"] == record["panel"]
        and len(labels) == len(task.blocks[0]) == len(set(labels)),
        "Broken comparison",
    )
    before = check(previous, *unpack_policy(proof))
    w, mu = unpack_policy(record)
    now = check(task, w, mu)
    require(now.exact and before.exact and now.high <= before.high, "Invalid minimum")
    (mix,) = w
    step = panel.counts[0] * SCALE
    limit = dict(
        panel=name,
        candidates=len(labels),
        active=len(mix),
        earlier=float(before.high / step),
        reads=float(now.high / step),
        reduction=float((before.high - now.high) / step),
        **{
            k: float(-s / (n * SCALE))
            for k, s, n in zip(QUALITY, now.losses, panel.counts, strict=True)
        },
    )
    shares = [dict(panel=name, method=labels[k], share=float(v)) for k, v in sorted(mix.items())]
    return limit, shares


@dataclass
class Fixed:
    panel: object
    controls: list
    table: np.ndarray

    @classmethod
    def from_store(cls, panel, archive):
        parts = COLLECTIONS[panel.name]
        counts, t = (
            np.concatenate([archive[p + "_" + k] for p in parts]) for k in ("counts", "table")
        )
        rows = panel.controls["retrieval_8"]
        require(
            np.array_equal(
                counts, np.asarray([[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in rows])
            )
            and counts.sum(0).tolist() == panel.counts
            and np.array_equal(panel.table[:, [0, 8]], t[:, :2]),
            "Lost reference or ordering",
        )
        return cls(panel, fixed_columns(counts, t), t[:, 2:])

    def extend(self, task):
        (old,) = task.blocks
        require(len(old) == len(EARLIER) and len(ALL) == 6345, "Incomplete earlier comparison")
        return Problem([list(old) + self.controls], task.budget)

    def scores(self, before):
        w, names, prior, _ = before
        winners, current = list(names), prior.copy()
        n = w @ np.array([r["n"] for r in self.panel.controls["retrieval_8"]])
        data = exact_score(self.table)
        stats = []
        for k in range(1, 9):
            use = np.flatnonzero(DEPTH == k)
            scores = (w @ data[:, use]) / n[:, None]
            current[:, k] = np.maximum(prior[:, k], scores.max(1))
            if current[0, k] > prior[0, k]:
                winners[k] = tuple(CONTROL)[use[scores[0].argmax()]]
            stats.append(
                dict(
                    panel=self.panel.name,
                    depth=k,
                    old=names[k],
                    method=winners[k],
                    previous=prior[0, k],
                    f1=current[0, k],
                    improved=int(np.count_nonzero(current[1:, k] > prior[1:, k] + 1e-12)),
                    draws=len(w) - 1,
                )
            )
        require(
            np.all(current >= prior) and np.array_equal(current[:, 0], prior[:, 0]),
            "Weaker controls",
        )
        return (w, winners, current, prior), stats


def redrawn(weights, rows, delta, budget):
    """Update sums using the same paired denominators. Each stratum is its own queue."""
    original = transforms(rows, weights, MEASURES)
    out = {k: v.copy() for k, v in original.items()}
    d = weights @ np.array([[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in rows])
    sections = tuple(dict.fromkeys(r["panel"] for r in rows))
    groups = np.array([[r["n"] if r["panel"] == s else 0 for s in sections] for r in rows])
    by_panel = (weights @ groups) * budget // 16
    purchases = weights @ np.array(
        [[r["reads"] if r["panel"] == s else 0 for s in sections] for r in rows]
    )
    total, old = by_panel.sum(1), purchases.sum(1)
    # Opposite adjustments in two queues cancel in cost but can both improve an answer.
    changed = np.abs(by_panel - purchases).sum(1)
    require(
        delta.shape == (len(weights), 5)
        and np.isfinite(delta).all()
        and not delta[0].any()
        and np.array_equal(total - old, delta[:, 0])
        and np.all(np.abs(delta[:, 1:]) <= changed[:, None] + 1e-8)
        and (delta[:, 2] == np.floor(delta[:, 2])).all(),
        "Mismatch after reallocation",
    )
    out["reads"] = total / d[:, 0]
    for j, k in enumerate(QUALITY):
        adjust = delta[:, 1 + j] / d[:, j]
        name = k.split("_")[0]
        out[k] += adjust
        out[name] += adjust
        require(((out[name] >= -1e-10) & (out[name] <= 1 + 1e-10)).all(), "Score out of range")
    return original, out


def assess(section, local, queue, delta, inputs, terms=None):
    w, names, frontier, previous = inputs
    terms = terms or {k: STUDIES[TRIALS[k][0]][1] for k in queue}
    require(delta.shape == (len(queue), len(w), 5), "Wrong queue adjustments")
    decision, changes, rivals, contrast = [], [], [], []
    first = None
    for j, key in enumerate(queue):
        row = dict(panel=section, method=key)
        initial, updated = redrawn(w, local[key], delta[j], terms[key])
        certificate = {}
        for metric in MEASURES:
            x = updated[metric]
            certificate[metric] = interval(x)
            frozen = interval(initial[metric])
            changes.append(
                dict(
                    **row,
                    measure=metric,
                    **certificate[metric],
                    frozen_low=frozen["lo99"],
                    frozen_high=frozen["hi99"],
                    changed=int(np.count_nonzero(np.abs(x[1:] - initial[metric][1:]) > 1e-12)),
                )
            )
            if first is not None:
                contrast.append(dict(**row, measure=metric, **interval(first[metric] - x)))
        if first is None:
            first = updated
        ok = all(certificate[k]["estimate"] >= -0.01 for k in QUALITY)
        safe = all(certificate[k]["lo99"] >= -0.01 for k in QUALITY)
        decision.append(
            dict(
                **row,
                quality=int(ok),
                strong_quality=int(safe),
                reads=updated["reads"][0],
                upper=certificate["reads"]["hi99"],
                worst_work=updated["reads"].max(),
                pass_mean=int(ok and updated["reads"][0] <= 1),
                pass_all=int(safe and updated["reads"].max() <= 1),
                fewer=int(np.sum(delta[j, 1:, 0] < 0)),
                extra=int(np.sum(delta[j, 1:, 0] > 0)),
                mean_shift=np.abs(delta[j, 1:, 0]).mean(),
                max_shift=int(np.max(np.abs(delta[j, :, 0]))),
            )
        )
        best, a, b, f = envelope(frontier, updated["reads"])
        left = a[0] if f[0] < 1 else b[0]
        right = b[0] if f[0] > 0 else a[0]
        old = envelope(previous[:1], updated["reads"][:1])[0][0]
        require(best[0] >= old - 1e-12, "Incorrect fixed competitor")
        rivals.append(
            dict(
                **row,
                reads=updated["reads"][0],
                left=names[left],
                right=names[right],
                share=f[0] if left != right else 0.0,
                old=old,
                alternative=best[0],
                **interval(updated["f1"] - best),
            )
        )
    for k, data in local.items():
        if k not in queue:
            previous = transforms(data, w, MEASURES)
            contrast.extend(
                dict(panel=section, method=k, measure=t, **interval(first[t] - previous[t]))
                for t in MEASURES
            )
    return dict(decision=decision, intervals=changes, paired=contrast, envelope=rivals)
