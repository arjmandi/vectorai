"""Source-only unit features and a per-book estimate of the language of future requests."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .landmarks import Dictionary
from .portrait import ensure
from .story_field import credit

VIEWS = {"empty": (0,), "match": (1, 2, 3), "effect": (4, 5, 6)}


def unit_stats(counts, price, scale, posting, pred):
    a = counts[:, posting]
    a.sort_indices()
    yes = a.copy()
    yes.data[:] = 1.0
    p, q = np.clip(pred, 0.001, 0.999).T
    active = (scale[:, 16] < 1).astype(float)
    rarity = np.log1p(1 / np.maximum(0.001, scale[:, 3]))
    weight = np.maximum(p - q, 0)
    z = np.column_stack(
        [
            np.ones(len(p)),
            active,
            p,
            q,
            p * active,
            q * active,
            p * rarity,
            weight * active,
            active * weight**2,
            active * np.sqrt(weight),
            active * scale[:, 13],
            active * scale[:, 4],
            active * scale[:, 24],
            active * scale[:, 25],
            active * (scale[:, 0] > 2),
            active * (scale[:, 3] > 0.3),
            active * scale[:, 15] * p,
            active * (scale[:, 3] < 0.1) * p,
        ]
    )
    h = a @ z
    only = yes @ z
    order = np.repeat(np.arange(len(price)), np.diff(a.indptr))
    peak = np.zeros((len(price), z.shape[1]))
    np.maximum.at(peak, order, z[a.indices])
    normal = np.maximum(1, h[:, :1])
    out = np.column_stack([h / normal, only / (price[:, None] + 4), peak])
    ensure(len(out) == len(price) and np.isfinite(out).all())
    return out


@dataclass
class Source:
    ranges: list
    cost: np.ndarray
    lexical: np.ndarray
    order: np.ndarray
    prior: np.ndarray
    tree: np.ndarray
    counts: csr_matrix
    dictionary: Dictionary
    forecast: np.ndarray
    x: np.ndarray


def source(ed, raw, ensemble, terms):
    ensure("label" not in raw and np.array_equal(ed.costs, raw["cost"]))
    t = ed.units()
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    ensure(len(ranges) > 1 and all(b > a for a, b in ranges))
    d = Dictionary.build([" ".join(t[a:b]) for a, b in ranges])
    f = terms(d)
    tree = ensemble.predict(raw)
    prior = credit(tree, topic=1.0, weight=(0.1, 0.15, 0.75))
    addr = np.concatenate([np.arange(a, b) for a, b in ranges])
    counts = d.queries([t[i] for i in addr])
    cuts = np.r_[0, np.cumsum([b - a for a, b in ranges])]
    stats = []
    slices = []
    for j, (a, b) in enumerate(ranges):
        ix = slice(d.ptr[j], d.ptr[j + 1])
        block = slice(cuts[j], cuts[j + 1])
        v = unit_stats(counts[block], ed.costs[a:b], d.features[ix], d.keys[ix], f[ix])
        stats.append(v)
        slices.append((int(cuts[j]), int(cuts[j + 1])))
    additional = np.vstack(stats)
    basic = np.column_stack(
        [
            raw["local"],
            raw["extra"],
            tree,
            prior,
            raw["central"],
            np.r_[0, raw["adj"]],
            np.r_[raw["adj"], 0],
            ed.costs,
        ]
    )
    x = np.ascontiguousarray(np.column_stack([basic[addr], additional]), "f")
    ensure(x.shape[0] == len(addr) and np.isfinite(x).all())
    from .story_signals import LEX

    lexical = np.array([len(LEX.findall(t[i])) for i in addr])
    return Source(slices, ed.costs[addr], lexical, addr, prior[addr], tree[addr], counts, d, f, x)
