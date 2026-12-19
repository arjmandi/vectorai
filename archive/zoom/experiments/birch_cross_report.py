"""Conditional paired effects of changing a response or changing a fitted head."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import WIDTHS, check
from src.guten_price import price_draws
from src.sparse_budget import INDEX
from src.velocity_store import check_seals

from .birch_cross import CELLS, FIELDS, SPLITS, audit, diagonal, file
from .birch_select import budget
from .common import write
from .defer_report import band
from .guten_data import catalog
from .reader_replay import records
from .veto_views import arrays

RULES = ("next_1_8_6", "second_1_8_5", "initial_2_8_14", *(f"fixed{i}" for i in range(33)))
EDGES = (
    ("replies_given_earlier_fit", 1, 0),
    ("replies_given_later_fit", 3, 2),
    ("fit_given_earlier_replies", 2, 0),
    ("fit_given_later_replies", 3, 1),
    ("joint", 3, 0),
)


def source(split):
    off = arrays(file(split))
    books = catalog(split)
    check(off.pop("book").tolist() == [int(m["book"]) for m in books])
    earlier, later = diagonal(split)
    check(set(off) == set(earlier) == set(later))
    data = {
        k: np.concatenate((earlier[k][:, None], v, later[k][:, None]), axis=1)
        for k, v in off.items()
    }
    for i, m in enumerate(books):
        audit({k: data[k][i] for k in FIELDS}, int(m["words"]))
    check(data["hits"].shape == data["starts"].shape == data["original"].shape)
    check(data["hits"].dtype == bool and np.all(np.diff(data["hits"].astype(int), axis=-1) >= 0))
    check(np.all(data["hits"][:, :, :, 0] == data["hits"][:, :1, :, 0]))
    return data


def aggregate(data, rule, readers):
    n = len(data["hits"])
    cost = np.stack([r.trace(INDEX[rule]) for r in readers]).reshape(4, 3, n, 30)
    starts, hits = [
        x[
            np.arange(n)[None, :, None],
            np.arange(4)[:, None, None],
            np.arange(30)[None, None, :],
            cost[:, 0],
        ]
        for x in (data["starts"], data["hits"])
    ]
    check(starts.shape == hits.shape == (4, n, 30, 3))
    if INDEX[rule].family in ("fixed", "initial"):
        check(np.all(cost == cost[:1]))
    return cost, starts, hits


def changes(split, data, summary, effects, interactions):
    n = len(data["hits"])
    samples = price_draws(201246, 10000, n)
    readers = [budget(data, j) for j in range(4)]
    for rule in RULES:
        pay, starts, hits = aggregate(data, rule, readers)
        tag = dict(split=split, method=rule, primary=int(rule == RULES[0]))
        for i, k in enumerate(CELLS):
            a, b, c = hits[i].sum((0, 1))
            p, q, t = pay[i].sum((1, 2))
            summary.append(
                dict(
                    **tag,
                    case=k,
                    short=a,
                    mid=b,
                    long=c,
                    hits=a + b + c,
                    reads=p,
                    rounds=q,
                    tokens=t,
                )
            )
        for j, width in enumerate(("all", *map(str, WIDTHS))):
            sl = slice(None) if j == 0 else slice(j - 1, j)
            mark = hits[..., sl]
            addr = starts[..., sl]
            scale = 100 / mark[0].size
            counts = mark.sum((2, 3))
            draws = (samples @ counts.T) * scale
            ab = draws[:, 3] - draws[:, 2] - draws[:, 1] + draws[:, 0]
            key = dict(**tag, width=width)
            interactions.append(dict(**key, views=mark[0].size, **band("points", ab)))
            for name, a, b in EDGES:
                y = mark[a]
                x = mark[b]
                delta = addr[a] != addr[b]
                check(np.all((x != y) <= delta))
                effects.append(
                    dict(
                        **key,
                        effect=name,
                        views=x.size,
                        hits=y.sum(),
                        other=x.sum(),
                        gained=(y & ~x).sum(),
                        lost=(x & ~y).sum(),
                        moved=delta.sum(),
                        different=(pay[a, 0] != pay[b, 0]).sum(),
                        tokens=(pay[a, 2] - pay[b, 2]).sum(),
                        **band("points", draws[:, a] - draws[:, b]),
                    )
                )


def main(verify):
    check_seals(
        "BIRCH-CROSS-PLAN",
        "BIRCH-CROSS-CODE",
        "BIRCH-CROSS-VIEWS",
        "BIRCH-CROSS-REPORT-CODE",
        "BIRCH-SELECT-CODE",
        "BIRCH-CHOICE",
        "POOL-CHOICE",
        "DEFER-CORE",
        "SPARSE-PATHS-CODE",
    )
    if verify:
        check_seals("BIRCH-CROSS-REPORT")
    out = dict(summary=[], changes=[], interaction=[])
    for split in SPLITS:
        changes(split, source(split), *out.values())
    for k, data in out.items():
        name = "birch_cross_" + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, data)
        table = records(name)
        for r, v in zip(data, table, strict=True):
            check(set(r) == set(v))
            for key, x in r.items():
                if isinstance(x, (float, np.floating)):
                    check(np.isclose(float(v[key]), x, rtol=1e-10, atol=1e-9))
                else:
                    check(v[key] == str(x))
        print("verified", name, len(data))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
