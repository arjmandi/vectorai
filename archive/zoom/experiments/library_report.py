"""Independent, title-clustered grading of (already selected) source addresses."""

from itertools import product

import numpy as np
import pandas as pd

from src.library_search import LEVELS

from .common import bootstrap, write
from .library_choice import Truth
from .race_panel import CAPS, display

PRIMARY = ("at8", "at32", "single1024", "nested1024", "nested")


def extract(portion, words):
    cost = words[portion]
    priority = np.broadcast_to(-np.arange(portion.shape[1], dtype="d"), portion.shape)
    out = {}
    for mode in ("single", "nested"):
        actual = display(priority, cost, mode)
        if np.any((actual * cost[:, None, :]).sum(2) > np.array(CAPS[mode][0])):
            raise ArithmeticError("Over word budget")
        if mode == "nested" and (actual[:, :-1] & ~actual[:, 1:]).any():
            raise ArithmeticError("Lost material")
        out[mode] = actual
    return out


class Evaluation:
    def __init__(self, part):
        self.book = Truth(part)
        self.rows = []
        self.table = {}
        self.books = []
        self.changes = []
        self.scan = {}

    def evaluate(self, name, views):
        b = self.book
        output = extract(views[32], b.words)
        sets = np.sort(views[32], axis=1)
        if 8 in views:
            old = views[8]
            dropped = (~np.any(old[:, :, None] == sets[:, None, :], axis=2)).sum(1)
            self.changes.append(
                dict(name=name, n=len(old), changed=int((dropped > 0).sum()), lost=dropped.sum())
            )
        checks = {}
        for method in ("primary", "strict"):
            each = {}
            for k, selected in views.items():
                hit = b.evaluate(selected, method)
                fraction = np.bitwise_count(np.bitwise_or.reduce(hit, 1)) / b.need
                each[f"at{k}"] = (
                    fraction[:, None],
                    b.words[selected].sum(1, keepdims=True),
                    np.ones((len(selected), 1)) * k,
                )
                if k == 32:
                    q = b.words[selected]
                    for mode, visible in output.items():
                        found = hit[:, None, :] * visible
                        covered = (
                            np.bitwise_count(np.bitwise_or.reduce(found, axis=-1)) / b.need[:, None]
                        )
                        used = (q[:, None, :] * visible).sum(2)
                        for i, c in enumerate(CAPS[mode][0]):
                            each[mode + str(c)] = (
                                covered[:, i : i + 1],
                                used[:, i : i + 1],
                                visible[:, i].sum(1, keepdims=True),
                            )
                        if mode == "nested":
                            each[mode] = (covered, used, visible.sum(2))
            checks[method] = each
        for group, mask in b.groups.items():
            items = checks["strict" if group == "strict" else "primary"]
            for contract, (u, words, shown) in items.items():
                vals = dict(
                    complete=(u == 1).mean(1),
                    coverage=u.mean(1),
                    any=(u > 0).mean(1),
                    words=words.mean(1),
                    shown=shown.mean(1),
                )
                self.rows.append(
                    dict(
                        model=name,
                        group=group,
                        view=contract,
                        n=mask.sum(),
                        **{k: v[mask].mean() for k, v in vals.items()},
                    )
                )
                if group == "primary":
                    y = vals["complete"]
                    z = vals["coverage"]
                    self.table[name, contract] = np.array([y, z]).T
                    if contract in PRIMARY:
                        for j in np.unique(b.id[mask]):
                            active = mask & (b.id == j)
                            self.books.append(
                                dict(
                                    model=name,
                                    view=contract,
                                    book=j,
                                    n=active.sum(),
                                    complete=y[active].mean(),
                                    coverage=z[active].mean(),
                                )
                            )

    def finish(self, tag, main, extra=()):
        mask = self.book.groups["primary"]
        rows = []
        data = pd.DataFrame(self.rows)
        names = data.model.unique()
        for name, base, view in product([main, *extra], names, PRIMARY):
            if name == base or (name, view) not in self.table or (base, view) not in self.table:
                continue
            if name != main and base not in (main, "top1", "top2", "equal", "rrf3", "bm", "bge"):
                continue
            obs = self.table[name, view]
            control = self.table[base, view]
            for i, metric in enumerate(("complete", "coverage")):
                delta = (obs - control)[mask, i]
                ids = self.book.id[mask]
                d, lo, hi = bootstrap(delta, ids, n=5000, seed=1432)
                drop = [delta[ids != j].mean() for j in np.unique(ids)]
                rows.append(
                    dict(
                        model=name,
                        base=base,
                        view=view,
                        metric=metric,
                        n=len(ids),
                        titles=len(drop),
                        difference=d,
                        low=lo,
                        high=hi,
                        removed_low=min(drop),
                        removed_high=max(drop),
                        positive=(delta > 0).sum(),
                        negative=(delta < 0).sum(),
                    )
                )
        write(tag + "_quality", self.rows)
        write(tag + "_books", self.books)
        write(tag + "_changes", self.changes)
        write(tag + "_diff", rows)
        t = data.query("group=='primary' and view in ['at8','at32','single1024','nested']")
        print(
            t.pivot_table(index="model", columns="view", values="complete")
            .round(5)
            .sort_values("at32", ascending=False)
            .to_string(),
            flush=True,
        )


def prefix(ids):
    return {k: ids[:, :k] for k in LEVELS if k <= ids.shape[1]}
