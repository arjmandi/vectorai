"""A common reader of fields at different scales and bit depths."""

import json
from dataclasses import replace

import numpy as np

from .grove_profile import FITTED, density, select
from .grove_profile import METHODS as BASE
from .guten import check
from .guten_clauses import describe
from .guten_features import feature_rows
from .sparse_model import LAYERS
from .sparse_model import TreeSet as Trees

FROZEN = {"level1": "one", "level2": "two", "level4": "four"}
METHODS = (*BASE, *FROZEN)
PRIMARY = "plus"
PRIOR = "next_1_8_6"


def source(mode):
    check(mode in METHODS)
    return mode if mode in FITTED else "eight"


def select_field(fields, mode):
    check(mode in METHODS)
    return select(fields, FROZEN.get(mode, mode))


def positions(p, left, right):
    """Mean word center coordinate and first maximum on a uniform grid."""
    width = right - left
    r = p.shape[-1]
    address = (np.arange(r) + 0.5) / r
    mark = left - 0.5
    mean = mark + width * (p * address).sum(-1)
    peak = mark + width * address[p.argmax(-1)]
    return mean, peak


def augmented(record, values):
    names = (*record.names, *("cell_" + k for k in values))
    extra = np.stack(list(values.values()), axis=-1).astype("f")
    check(len(names) == len(set(names)) and np.isfinite(extra).all())
    return replace(
        record, names=names, x=np.ascontiguousarray(np.concatenate((record.x, extra), axis=-1))
    )


def observations(data, mode, kind):
    check(mode in METHODS and kind in ("initial", "read"))
    base = feature_rows(data, kind)
    z = data["cells"]
    p = density(z)
    r = p.shape[-1]
    left, right = data["left"], data["right"]
    check(p.shape[:-1] == left.shape == base.anchor.shape)
    mean, peak = positions(p, left, right)
    score = z[:, :, 0].astype("d")
    mx = z[:, :, 3, 0]
    level = z[:, :, 4, 0]
    lines = dict(local=score.mean(-1), best=score.max(-1), token=mx, level=level)
    vals = {}
    for k, v in lines.items():
        vals[k] = v
        vals[k + "_lead"] = v - v[:, :1]
    vals.update(
        spread=lines["best"] - lines["local"],
        across=mx - level,
        concentration=r * (p * p).sum(-1),
        strong=r * p.max(-1),
        skew=np.abs(z[:, :, 1] - z[:, :, 2]).sum(-1),
        mean=mean - left,
        top=peak - left,
        separation=np.abs(mean - peak),
        clue_mean=np.abs(mean - data["peak"]),
        clue_top=np.abs(peak - data["peak"]),
        fraction=(mean - left + 0.5) / (right - left),
    )
    if kind == "read":
        vals.update(answer_mean=np.abs(base.anchor - mean), answer_top=np.abs(base.anchor - peak))
    return augmented(base, vals)


def endpoint(weights, partial, left, right, g, address):
    """Gather integrals without storing a fresh copy of the field per interval."""
    r = weights.shape[1]
    width = right[g] - left[g]
    x = r * np.clip(address - left[g], 0, width) / width
    j = np.minimum(x.astype(int), r - 1)
    return partial[g, j] + weights[g, j] * (x - j)


def detail(library, questions, data, i, j, kind):
    """The density is an extra source. The original syntactic features are unchanged."""
    clause = describe(*library, questions, data, i, j, kind)
    g = clause.groups
    z = data["cells"][i, j]
    p = density(z[:, None])[:, 0]
    left, right = data["left"][i, j], data["right"][i, j]
    mean, peak = positions(p, left, right)
    a, b = clause.spans.T
    partial = np.column_stack((np.zeros(len(p)), np.cumsum(p, axis=1)))
    start = endpoint(p, partial, left, right, g, a)
    end = endpoint(p, partial, left, right, g, b)
    amount = end - start
    check((start >= -1e-10).all() and (end <= 1 + 1e-10).all() and (amount >= -1e-10).all())
    width = b - a
    h = (a + b - 1) * 0.5
    size = right - left
    values = dict(
        amount=amount,
        before=start,
        after=1 - end,
        per=amount * size[g] / width,
        amount_scaled=amount / np.sqrt(5 + width),
        mean_gap=np.abs(h - mean[g]),
        top_gap=np.abs(h - peak[g]),
        mean_inside=(a <= mean[g] + 0.5) & (mean[g] + 0.5 < b),
        top_inside=(a <= peak[g] + 0.5) & (peak[g] + 0.5 < b),
        balance=np.abs(start - (1 - end)),
        skew=end + start - 1,
    )
    return augmented(clause, values)


class TreeSet(Trees):
    def __init__(self, path, mode):
        import lightgbm as lgb

        record = json.loads(path.read_bytes())
        check(record["mode"] == source(mode))
        data = record["weights"]
        self.mode = mode
        self.entries = {}
        for s, t in LAYERS:
            item = data[s + "." + t]
            self.entries[s, t] = (tuple(item["inputs"]), lgb.Booster(model_str=item["model"]))
        check(len(data) == len(LAYERS))
