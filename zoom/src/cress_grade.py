"""Numerical book totals and development choices. No model or private files needed."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .cress_finish import BILL, menu
from .cress_store import table
from .data import RESULTS
from .guten import check
from .poppy_evaluation import CHANGE, OUTPUT
from .poppy_store import PER, SPLITS
from .velocity_store import check_seals
from .verbena_cost import CONDITIONS

BUDGET = 8
EXCLUDED = ("power", "greedy", "variance")
STUDIES = ("joint", "answer", "support")
GROUPS = ("all", "many", "diffuse")
OLD = 220
MEASURES = ("f1", "hit")


@lru_cache(maxsize=1)
def flags():
    m = menu()
    c = m.choices
    decision = np.array([v.reader == "predicted" for v in c])
    kind = np.array([v.plan.kind for v in c])
    order = np.array([v.plan.order for v in c])
    nested = np.array([v.mode == "nested" for v in c])
    direct = ~np.isin(order, EXCLUDED) & (kind != "shuffle")
    eligible = np.repeat(m.refs, 2)
    return dict(
        predicted=decision,
        kind=kind,
        order=order,
        nested=nested,
        direct=direct,
        owner=eligible,
        primary=(kind == "stop") & (order == "power") & decision & nested,
        full=(kind == "all") & decision & nested,
        steady=(kind == "exact") | (kind == "all"),
    )


def path_for(split):
    check(split in SPLITS)
    return RESULTS / ("cress_" + split + "_books.npz")


@dataclass(frozen=True)
class Grades:
    books: np.ndarray
    old: tuple
    count: np.ndarray
    scores: np.ndarray
    prices: np.ndarray
    extra: np.ndarray
    transitions: np.ndarray

    @property
    def names(self):
        return menu().names + self.old

    def group(self, key):
        h = CONDITIONS.index(key)
        j = (h + 1) // 2
        n = self.count[:, j]
        y = self.scores[:, j]
        p = self.prices[:, j]
        if h and not h % 2:
            n = self.count[:, 0] - n
            y = self.scores[:, 0] - y
            p = self.prices[:, 0] - p
        return n, y, p

    def costs(self, values, charge="calls"):
        idx = BILL.index(charge)
        m = menu()
        check(values.shape[-2:] == (len(m.plans) + OLD, len(BILL)))
        owners = np.r_[flags()["owner"], len(m.plans) + np.arange(OLD)]
        return values[..., owners, idx]

    def validate(self, split):
        n = SPLITS[split]
        m = menu()
        size = len(m.choices) + OLD
        check(
            len(self.books) == len(set(self.books)) == n
            and len(self.old) == len(set(self.old)) == OLD
        )
        check(
            self.scores.shape == (n, 3, size, 3, 2)
            and self.prices.shape == (n, 3, len(m.plans) + OLD, len(BILL))
        )
        check(
            self.extra.shape == (n, size, 3, len(OUTPUT) - 2)
            and self.transitions.shape == (n, size, len(CHANGE))
        )
        check(self.count.shape == (n, 3) and np.all(self.count[:, 0] == PER))
        check((self.count >= 0).all() and (self.count <= PER).all())
        check(
            np.isfinite(self.scores).all()
            and (self.scores >= 0).all()
            and np.all(self.scores <= self.count[:, :, None, None, None] + 1.0e-9)
        )
        check(
            (self.prices >= 0).all() and np.all(self.prices[..., :3].sum(-1) == self.prices[..., 3])
        )
        check((self.extra >= 0).all() and (self.transitions >= 0).all())
        check(not self.extra[..., OUTPUT.index("broken") - 2].any())
        check(not self.transitions[:, :-OLD, CHANGE.index("lost")][:, flags()["nested"]].any())
        check(np.all(self.prices[:, 0, -OLD:, 3] <= 3 * PER))
        # Verify exact bills by price, including exhaustion and all objectives.
        exact = np.flatnonzero(m.exact)
        amount = self.prices[:, :, exact, 3].reshape(n, 3, -1, 33)
        check(np.all(amount == amount[:, :, :1, :]))
        check((np.diff(amount[:, :, 0, :], axis=-1) >= 0).all())
        check((amount[:, :, 0, -1] <= self.prices[:, :, np.flatnonzero(m.full)[0], 3]).all())
        check(
            np.all(
                self.prices[:, :, m.full.nonzero()[0], 3]
                == self.prices[:, :, m.full.nonzero()[0][:1], 3]
            )
        )
        return self


def unpack(data, split):
    m = menu()
    for col, ref in (
        ("names", m.names),
        ("billing", BILL),
        ("groups", GROUPS),
        ("metrics", OUTPUT),
        ("change", CHANGE),
    ):
        check(tuple(data[col]) == ref)
    return Grades(
        data["books"],
        tuple(map(str, data["inherited"])),
        data["count"],
        data["scores"],
        data["prices"],
        data["extras"],
        data["transitions"],
    ).validate(split)


def load(split):
    check_seals("CRESS-" + split.upper() + "-GRADED", "CRESS-GRADE-CODE")
    with np.load(path_for(split)) as f:
        return unpack(f, split)


def choose(grade):
    info = flags()
    n, y, price = grade.group("all")
    check(n.sum() == 480)
    score = y.sum(0) * 100 / n.sum()
    bill = grade.costs(price.sum(0))
    allowed = bill <= BUDGET * n.sum()
    direct = np.r_[info["direct"], np.ones(OLD, bool)] & allowed
    check(direct[-OLD:].all())
    base = score[direct].max(0)
    out = []
    for group, mask, goals in (
        ("field", info["primary"] & allowed[:-OLD], STUDIES),
        ("direct", info["direct"] & info["nested"] & allowed[:-OLD], STUDIES),
        ("all", info["full"], ("joint",)),
    ):
        for goal in goals:
            dim = {"joint": [0, 1], "answer": [0], "support": [1]}[goal]
            margin = (score - base)[:, :, dim]
            values = margin.round(10)

            def order(j, values=values):
                return (values[j].min(), values[j].mean(), -int(bill[j]), -int(j))

            ids = np.flatnonzero(mask)
            winner = max(ids, key=order)
            out.append(
                dict(
                    family=group,
                    goal=goal,
                    name=menu().names[winner],
                    index=winner,
                    policies=len(ids),
                    controls=int(direct.sum()),
                    calls=int(bill[winner]),
                    mean_calls=bill[winner] / n.sum(),
                    worst=margin[winner].min(),
                    average=margin[winner].mean(),
                    f1=score[winner, :, 0].mean(),
                    hit=score[winner, :, 1].mean(),
                )
            )
    return out


def selected():
    check_seals("CRESS-SELECTED")
    previous = table("choice")
    current = choose(load("val"))
    for ref, item in zip(previous, current, strict=True):
        check(ref.keys() == item.keys())
        for k, v in item.items():
            if ref[k] != str(v):
                check(np.isclose(float(v), float(ref[k]), rtol=1.0e-10, atol=1.0e-9))
    return current
