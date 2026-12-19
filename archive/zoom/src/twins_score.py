"""Matched objective comparisons. The two editions of one novel travel together."""

import numpy as np

from .shelves_grade import NAMES, resamples, titles
from .twins_read import REPLACE
from .vertex_score import indices, task_position

CONTRASTS = tuple(
    ("faces_" + arm, other + "_" + arm, term)
    for arm in REPLACE
    for other in ("vector", "values")
    for term in ("error", "overlap", "complete8")
)
SEED = {"question": 49873, "title": 49874}
DRAWS = 20000


def collect(panel, idx):
    # Each method needs exactly four additive statistics.
    names = sorted({key for a, b, _ in CONTRASTS for key in (a, b)})
    cols = [0, 1, task_position("overlap"), task_position("complete8")]
    data = np.hstack([panel[r][idx][:, cols] for r in names])
    if not np.isfinite(data).all() or np.any(data[:, ::4] < 0) or np.any(data[:, 1::4] <= 0):
        raise ValueError("Check squared distances")

    def read(x):
        z = x.reshape(*x.shape[:-1], len(names), len(cols))
        values = {
            "error": np.sqrt(z[..., 0] / z[..., 1]),
            "overlap": z[..., 2],
            "complete8": z[..., 3],
        }
        return np.stack(
            [
                np.stack([values[k][..., names.index(key)] for key in (a, b)], axis=-1)
                for a, b, k in CONTRASTS
            ],
            axis=-2,
        )

    return data, read


def paired(labels, panel, unit, drop=False, draws=DRAWS):
    if (
        unit not in SEED
        or draws < 1
        or len(CONTRASTS) != 18
        or not all(t.shape == (len(labels), len(NAMES) + 1) for t in panel.values())
    ):
        raise ValueError("Check interval contract")
    idx, sizes = indices(labels, labels != 37 if drop else np.ones(len(labels), bool))
    x, read = collect(panel, idx)
    if unit == "title":
        x = titles(x, sizes)
    obs = read(x.mean(axis=0))
    rng = np.random.default_rng(SEED[unit])
    trial = np.empty((draws, len(CONTRASTS)))
    for start in range(0, draws, 128):
        m = min(128, draws - start)
        h = read(resamples(rng, unit, sizes, m) @ x)
        trial[start : start + m] = h[..., 0] - h[..., 1]
    tail = 0.025 / len(CONTRASTS)
    limits = np.quantile(trial, (0.025, 0.975, tail, 1 - tail), axis=0).T
    output = []
    for (a, b, term), (left, right), ci in zip(CONTRASTS, obs, limits, strict=True):
        lo, hi, lower, upper = ci
        output.append(
            dict(
                subset="drop37" if drop else "all",
                unit="work" if unit == "title" else unit,
                works=len(sizes),
                requests=len(idx),
                reader=a,
                control=b,
                metric=term,
                value=float(left),
                baseline=float(right),
                estimate=float(left - right),
                lo=lo,
                hi=hi,
                lower=lower,
                upper=upper,
                draws=draws,
                seed=SEED[unit],
            )
        )
    return output
