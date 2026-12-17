"""Predict only the utility of whole answers seen within one ordered prefix."""

import numpy as np

from .jury import choose
from .lily import components
from .lily_model import PIVOTS, check, reduce

RANKS = (1, 2, 4, 6)
FIELDS = tuple("rank" + str(r) for r in RANKS)
PRIMARY = "both"
PLAIN = ("direct", "membership", "separate")
INERTIA = {f"{k}_keep{n}": (k, n / 100) for k in ("direct", "rank6", PRIMARY) for n in (5, 10)}
REGULAR = (*FIELDS, *PLAIN, PRIMARY)
METHODS = (*REGULAR, *INERTIA)
EXTRA = (*PLAIN, "direct_keep5", "direct_keep10")


def offered(data):
    h = data["question"]
    addr = data["prefix"]
    has = addr >= 0
    check(np.array_equal(has, np.arange(addr.shape[1]) < data["n"][:, None]))
    size = np.where(has, data["lengths"][h[:, None], addr.clip(min=0)], 0)
    check(np.array_equal(reduce(data["membership"], data["mask"]), size))
    return size, has


def coordinates(data, values):
    size, has = offered(data)
    incidence = data["membership"]
    check(values.shape == (len(incidence), len(PIVOTS)))
    per = np.stack(
        [reduce(incidence * values[:, i, None], data["mask"]) for i in range(len(PIVOTS))], axis=2
    )
    c, _ = components(np.maximum(1, size), PIVOTS)
    proj = 2 * np.cumsum(c * per, axis=2)
    check(np.all(proj[size == 0] == 0) and np.all(proj[~has] == 0))
    return proj


def scores(data, models):
    size, has = offered(data)
    proj = coordinates(data, models["moment"])
    table = {k: proj[:, :, r - 1].clip(0, 1) for k, r in zip(FIELDS, RANKS, strict=True)}
    hits = reduce(data["membership"] * models["membership"][:, None].clip(0, 1), data["mask"])
    lengths = np.zeros(len(size))
    lengths[data["mask"] > 0] = models["length"].clip(min=0)
    membership = (2 * hits / np.maximum(1, size + lengths[:, None])).clip(0, 1)
    direct = np.zeros_like(size, dtype=float)
    direct[has] = models["direct"].clip(0, 1)
    direct[size == 0] = 0
    table.update(
        direct=direct,
        membership=membership,
        separate=(direct + membership) / 2,
        both=(direct + table["rank6"]) / 2,
    )
    check(tuple(table) == REGULAR)
    for x in table.values():
        check(np.isfinite(x).all() and (x[size == 0] == 0).all() and ((0 <= x) & (x <= 1)).all())
    return table


def indices(data, order):
    n = len(data["ids"])
    h = data["question"]
    check(len(h) % n == 0 and order.ndim == 2 and all(len(set(t)) == len(t) for t in order))
    a = len(h) // n
    check(np.array_equal(h, np.repeat(np.arange(n), a)))
    p = data["prefix"].reshape(n, a, -1)
    check((p == p[:1]).all() and 2 <= order.shape[1] <= p.shape[2])
    ix = {tuple(row[row >= 0]): i for i, row in enumerate(p[0])}
    check(len(ix) == a)
    return {
        j: np.arange(n)[:, None] * a + np.array([ix[tuple(t[:j])] for t in order])[None, :]
        for j in range(2, order.shape[1] + 1)
    }


def select(data, order, table):
    ids = indices(data, order)
    n = len(data["ids"])
    s = {k: np.zeros((n, *order.shape), dtype=int) for k in METHODS}
    for t, index in ids.items():
        local = {k: v[index, :t] for k, v in table.items()}
        for k, score in local.items():
            s[k][:, :, t - 1] = choose(score)
        for k, (other, penalty) in INERTIA.items():
            s[k][:, :, t - 1] = choose(local[other], s[k][:, :, t - 2], penalty)
    picked = {}
    for k, v in s.items():
        check(((v >= 0) & (v <= np.arange(order.shape[1]))).all())
        picked[k] = np.take_along_axis(order[None, :, :], v, axis=2)
    return picked


def verify(data, order, table, chosen):
    """Truncate the order and erase later and alternative prefixes' estimates."""
    index = indices(data, order)
    for j in range(2, order.shape[1] + 1):
        for f in range(len(order)):
            restricted = order[f : f + 1, :j]
            blind = {k: np.full_like(x, np.nan) for k, x in table.items()}
            for t in range(2, j + 1):
                key = index[t][:, f]
                for k, x in table.items():
                    blind[k][key, :t] = x[key, :t]
            current = select(data, restricted, blind)
            check(all(np.array_equal(chosen[k][:, f : f + 1, :j], v) for k, v in current.items()))
