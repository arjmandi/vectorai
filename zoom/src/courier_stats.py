"""Independent resampling of article totals and service blocks inside each deployment."""

from dataclasses import dataclass

import numpy as np

from .courier_contract import SEED

METRICS = ("f1", "source", "late", "hard", "em", "supported", "match", "displaced")
EVAL = METRICS[:4]
NUMERIC = ("n", "late_n", "hard_n")
DRAWS = 20_000


@dataclass
class Panel:
    labels: tuple
    # Each row of counts is n, late_n, hard_n. Each entry is an article or a service block.
    counts: np.ndarray
    totals: np.ndarray
    timer: np.ndarray
    setup: np.ndarray

    def __post_init__(self):
        a, b = len(self.counts), len(self.labels)
        if (
            self.counts.shape != (a, 3)
            or self.totals.shape != (a, b, len(METRICS))
            or self.setup.shape != (b,)
            or self.timer.ndim != 2
            or self.timer.shape[1] != b
            or not len(self.timer)
            or not a
            or b < 2
            or len(set(self.labels)) != b
            or self.counts.min() < 0
            or (self.counts[:, 0] < 1).any()
            or np.any(self.counts[:, 1:] > self.counts[:, :1])
            or self.timer.min() <= 0
            or self.setup.min() < 0
            or self.totals.min() < -1e-8
            or np.any(self.totals > divisor(self.counts)[:, None, :] + 1e-8)
            or not all(
                np.isfinite(v).all() for v in (self.counts, self.totals, self.timer, self.setup)
            )
        ):
            raise ValueError("Invalid grouped comparison")


def divisor(counts):
    return counts[..., [0, 0, 1, 2, 0, 0, 0, 0]]


def reduce_articles(labels, cluster, late, hard, outcome, timer, setup):
    """outcome is requests x services x metrics, with late/hard already masked."""
    keys, idx = np.unique(cluster, return_inverse=True)
    total = np.zeros((len(keys), len(labels), len(METRICS)))
    if (
        outcome.shape != (len(cluster), len(labels), len(METRICS))
        or late.shape != hard.shape
        or late.shape != cluster.shape
    ):
        raise ValueError("Incorrect request array")
    if np.any(outcome[~late, :, 2]) or np.any(outcome[~hard, :, 3]):
        raise ValueError("Subgroup numerator includes an ineligible request")
    np.add.at(total, idx, outcome)
    counts = np.column_stack([np.bincount(idx, weights=z) for z in [np.ones(len(idx)), late, hard]])
    return Panel(tuple(labels), counts, total, np.asarray(timer, float), np.asarray(setup, float))


def mean(sums, counts):
    if np.any(counts <= 0):
        raise ArithmeticError("Empty subgroup")
    return sums / divisor(counts)[..., None, :]


def sample(panels, draws=DRAWS):
    labels = panels[0].labels
    if any(p.labels != labels for p in panels[1:]) or draws < 1:
        raise ValueError("Incompatible panels")
    n = sum(p.counts.sum(0) for p in panels)
    scores = mean(sum(p.totals.sum(0) for p in panels), n)
    times = sum(p.timer.sum(0) + p.setup for p in panels)
    a = np.random.default_rng(SEED + 1)
    b = np.random.default_rng(SEED + 2)
    costs = np.zeros((draws, len(labels)))
    totals = np.zeros((draws, *scores.shape))
    counts = np.zeros((draws, 3))
    for p in panels:
        na, nb = len(p.counts), len(p.timer)
        wa = a.multinomial(na, np.ones(na) / na, size=draws).astype(float)
        wb = b.multinomial(nb, np.ones(nb) / nb, size=draws).astype(float)
        costs += wb @ p.timer + p.setup
        counts += wa @ p.counts
        totals += (wa @ p.totals.reshape(na, -1)).reshape(totals.shape)
    return n, scores, times, mean(totals, counts), costs


def limits(x, tail):
    return tuple(map(float, np.quantile(x, [0.025, 0.975, tail])))


def conclusion(panels, primary, base="fixed8", draws=DRAWS):
    labels = panels[0].labels
    i, j = labels.index(primary), labels.index(base)
    if i == j:
        raise ValueError("Primary must be distinct from the reference")
    n, s, t, bs, bt = sample(panels, draws)
    tail = 0.05 / (4 + len(labels) - 1)
    ok = np.all(s[:, :4] >= s[j, :4] - 0.01, axis=1)
    valid = [k for k in range(len(t)) if k != i and ok[k]]
    other = min(valid, key=lambda k: t[k])
    result = dict(
        primary=primary,
        reference=base,
        n=int(n[0]),
        late_n=int(n[1]),
        hard_n=int(n[2]),
        methods=len(labels),
        qualified=len(valid),
        fastest=labels[other],
        primary_s=t[i],
        competitor_s=t[other],
        speed=t[other] / t[i],
        tail=tail,
        passes_quality=bool(ok[i]),
        point=bool(ok[i] and t[other] >= 2 * t[i]),
    )
    effects = []
    qpass = True
    time_min = np.inf
    for k, key in enumerate(labels):
        if k == i:
            continue
        row = dict(primary=primary, control=key, qualifies=bool(ok[k]), speed=t[k] / t[i])
        row["lo"], row["hi"], row["family"] = limits(bt[:, k] / bt[:, i], tail)
        if ok[k]:
            time_min = min(time_min, row["family"])
        for h, metric in enumerate(METRICS):
            row[metric] = s[i, h] - s[k, h]
            low, high, sim = limits(bs[:, i, h] - bs[:, k, h], tail)
            row[metric + "_lo"], row[metric + "_hi"] = low, high
            if k == j and metric in EVAL:
                qpass = qpass and sim >= -0.01
                result[metric + "_lower"] = sim
        effects.append(row)
    result["time_lower"] = time_min
    result["quality_lower_pass"] = qpass
    result["joint"] = bool(result["point"] and qpass and time_min >= 2.0)
    rows = []
    for k, label in enumerate(labels):
        charge = sum(p.setup[k] for p in panels)
        rows.append(
            dict(
                method=label,
                **dict(zip(METRICS, s[k], strict=True)),
                qualifies=bool(ok[k]),
                setup=charge,
                service=t[k] - charge,
                seconds=t[k],
                speed8=t[j] / t[k],
            )
        )
    return rows, effects, result
