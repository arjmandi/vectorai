"""Accounting identity for extraction failures, including the irreducible word limit."""

import sys

import numpy as np
import pandas as pd

from src.library_search import take

from .common import write
from .race_live import LOCK
from .race_merge import restore
from .race_panel import Panel, display
from .swift_fit import State, chosen
from .volume_data import titles


def feasible(hit, words):
    # Some aligned passages have multiple acceptable locations. An earlier
    # address can also cover two equivalent annotations. Charge each address once.
    count = []
    for row, w in zip(hit, words, strict=True):
        cost = {0: 0}
        for j in np.flatnonzero(row):
            a, c = int(row[j]), int(w[j])
            for b, d in list(cost.items()):
                if c + d <= 1024 and c + d < cost.get(a | b, 1025):
                    cost[a | b] = c + d
        count.append(max(x.bit_count() for x in cost))
    return np.array(count)


def add(tab, j, v, active, ordered, shown, name):
    n = v.meta.needed[active]
    hit = v.hit[active]
    done = np.bitwise_count(np.bitwise_or.reduce(hit * shown[active], 1))
    first = take(v.hit, ordered)[active]
    budget = take(v.cost, ordered)[active]
    best = feasible(first, budget)
    if np.any(best < done) or np.any(best > n):
        raise ArithmeticError("Score exceeds feasibility")
    for d in (8, 24, 32, 48, 64, 96, 128, 256, 512):
        present = np.bitwise_count(np.bitwise_or.reduce(first[:, :d], 1))
        good = feasible(first[:, :d], budget[:, :d])
        for subgroup, keep in (("primary", n >= 1), ("four", v.meta.hops[active] == 4)):
            if not keep.any():
                continue
            outcomes = dict(
                recall=present / n,
                available=present == n,
                ceiling=good == n,
                upper=good / n,
                complete=done == n,
                coverage=done / n,
                missed=(done < n) & (present < n),
                over=(done < n) & (present == n) & (good < n),
                rank=(done < n) & (good == n),
                rescued=(done == n) & (present < n),
            )
            assert np.all(
                np.column_stack([outcomes[k] for k in ("missed", "over", "rank", "complete")]).sum(
                    1
                )
                == 1
            )
            tab.append(
                dict(
                    book=j,
                    subset=subgroup,
                    method=name,
                    depth=d,
                    n=keep.sum(),
                    **{k: y[keep].mean() for k, y in outcomes.items()},
                )
            )


def run():
    manifest, form = chosen()
    cfg = form[manifest["either_best"]]
    model = restore("swift-" + cfg.writer)
    rows = []
    for j in titles("test"):
        if j == 37:
            continue
        v = State(j, cfg.writer).labels()
        w = Panel(j)
        mask = v.subsets["primary"]
        assert np.array_equal(mask, w.meta.aligned)
        d = cfg.width
        score = cfg.value(model, v.prior, v.cost, v.sel[:, :d], v.z[:, :d])
        x = display(score, v.cost, "single")[:, 0]
        order = np.argsort(-v.prior, 1, kind="stable")
        add(rows, j, v, mask, order, x, "static")
        with np.load(LOCK / f"served-{j}.npz") as r:
            z = r["ids"]
            same = r["fixed96|single"]
            answer = np.unpackbits(same, axis=2, count=512)[:, 0].astype(bool)
        # Compare the real output with its own real 512 proposals, in first-stage order.
        # The internal 96 nominations follow a different ordering and do not limit the answer.
        from .volume_data import gold
        from .word_limits import full_labels

        w.ids = z
        w.hit = take(full_labels(w.x, gold(j))["hits"], z)
        w.cost = w.words[z]
        add(rows, j, w, mask, np.broadcast_to(np.arange(512), z.shape), answer, "context")
    write("swift_ceiling_books", rows)
    frame = pd.DataFrame(rows)
    out = frame.drop(columns="book").groupby(["method", "subset", "depth"], as_index=False).mean()
    out["n"] = frame.groupby(["method", "subset", "depth"]).n.sum().to_numpy()
    write("swift_ceiling", out.to_dict("records"))
    print(out[(out.subset == "primary") & out.depth.isin([64, 512])].to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] != ["test"]:
        raise ValueError("use test")
    run()
