"""Compare answer-bearing positions with fixed membership, question, article and source."""

import numpy as np

from .beacon import require
from .beacon_stats import draws
from .feather_grade import COLUMNS, COUNTS, SEED, article_rows, checked
from .verdict_policy import COLLECTIONS

METHODS = (
    "coupled",
    "exchange",
    "coupled_exchange",
    "exchange_coupled",
    "coupled_silent",
    "path",
    "step",
    "main",
)


def rows(panel, groups, quotes):
    require(tuple(quotes) == METHODS, "Incomplete fixed-location comparison")
    # Use the same article accumulator, with its treatment field assigned to the coupled model.
    renamed = {"equilibrium" if k == "coupled" else k: v for k, v in quotes.items()}
    tab = article_rows(panel, groups, "opening", renamed, np.ones(len(groups), dtype=bool))
    return {
        k: [dict(r, method=k) for r in tab["opening__" + ("equilibrium" if k == "coupled" else k)]]
        for k in quotes
    }


def summarize(data, panels=COLLECTIONS, repeat=10000):
    require(tuple(data) == METHODS, "Unknown model or order")
    results, paired = [], []
    for name, parts in panels.items():
        joint = {}
        for m in METHODS:
            chunks = []
            for tag in parts:
                items = [r for r in data[m] if r["panel"] == tag]
                require(all(r["method"] == m for r in items), "Unknown pairing")
                chunks.append(checked(items))
            sizes = list(map(len, chunks))
            if m == "coupled":
                before = sizes
            require(sizes == before, "Missing article")
            joint[m] = np.concatenate(chunks)
        ref = joint["coupled"]
        require(
            (ref[:, 5:7] == 0).all()
            and (ref[:, 8] == ref[:, 0]).all()
            and all(np.array_equal(ref[:, [0, 3]], values[:, [0, 3]]) for values in joint.values()),
            "Different opening paragraph hit or membership",
        )
        w = draws(before, n=repeat, seed=SEED)
        n = w @ ref[:, 0]
        require(n.min() > 0, "Empty resample")
        for m, values in joint.items():
            row = dict(panel=name, method=m, n=int(n[0]), articles=len(ref))
            total = values.sum(0)
            results.append(dict(**row, **dict(zip(COLUMNS, total[1:5] / n[0], strict=True))))
            if m != "coupled":
                diff = w @ (ref[:, 1:5] - values[:, 1:5]) / n[:, None]
                info = dict(**row, **dict(zip(COUNTS, map(int, total[5:]), strict=True)))
                for k, v in zip(COLUMNS, diff.T, strict=True):
                    lo, hi = np.quantile(v[1:], (0.025, 0.975))
                    info.update({k: v[0], k + "_lo": lo, k + "_hi": hi})
                paired.append(info)
    return results, paired


def confirm(results, old):
    table = {(r["panel"], r["method"]): r for r in old if r["role"] == "opening"}
    for r in results:
        k = r["method"]
        if k not in ("path", "main", "step"):
            continue
        row = table[r["panel"], "equilibrium" if k == "path" else k]
        require(
            all(abs(float(row[t]) - r[t]) < 1e-12 for t in (*COLUMNS, "n", "articles")),
            "Different prior grade",
        )
