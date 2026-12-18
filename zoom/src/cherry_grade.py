"""Replay all prices with the same future actions. Count paid, compact and terminal work."""

from dataclasses import dataclass

import numpy as np

from .cherry import BUDGET, DEFER, NAMES, terminal
from .guava import Bursts
from .guava_stats import paired
from .guten import check
from .lychee import bids
from .lychee_stats import extra
from .mango_grade import FIELDS, denominators
from .mango_stats import envelope
from .mint_grade import index
from .mint_rules import Panel
from .nectarine import ENTRY
from .nectarine_grade import Study as Earlier
from .nectarine_grade import budget, reallocate
from .sundew_grade import packages


def lengths(d, leader):
    y = d["lengths"]
    q = d["question"]
    width = np.minimum(y, 381 - q[:, None])
    chosen = width[np.arange(len(y)), leader]
    check((chosen >= 1).all() and (width + q[:, None] <= 381).all())
    return width, chosen


def verify_return(base, q, paths, inputs):
    result = []
    selection = []
    for depth in range(1, 9):
        obj = Panel.load(3, depth, q, paths, inputs)
        i = np.arange(len(obj.leader))
        expected = base.choices[3, depth - 1, ENTRY]
        known = obj.paid[i, obj.leader]
        diagonal = np.diagonal(obj.agreement, axis1=1, axis2=2)
        actual = terminal(
            obj.source,
            np.where(obj.paid, obj.likelihood[0], np.nan),
            obj.premium[-1],
            obj.paid,
            obj.incumbent,
            np.where(obj.paid, obj.estimates[:, :, 1], np.nan),
            np.where(obj.paid, diagonal[:, :8], np.nan),
            np.where(known, np.nan, obj.cheap),
            np.where(known, np.nan, diagonal[:, 8]),
        )
        check(
            np.array_equal(expected, actual)
            and np.array_equal(obj.paid.sum(1), np.full(len(i), depth))
        )
        selection.append(actual)
        result.append(
            dict(
                depth=depth,
                n=len(i),
                omitted=int(known.sum()),
                eligible=int((~known).sum()),
                compact=int((actual == 8).sum()),
                empty=int((obj.paid & (diagonal[:, :8] == 0)).sum()),
                changed=int((actual != expected).sum()),
            )
        )
    actions = np.column_stack([np.full(len(i), 8), *selection])
    return actions, result


@dataclass
class Work:
    order: np.ndarray
    leader: np.ndarray
    choice: np.ndarray
    widths: np.ndarray
    question: np.ndarray
    address: np.ndarray

    def trace(self, level):
        i = np.arange(len(self.order))
        seen = np.argsort(self.order, axis=1) < level[:, None]
        code = self.choice[i, level]
        source = np.where(code == 8, self.leader, code)
        check(np.all((code == 8) | seen[i, source]))
        known = seen[i, self.leader]
        check(np.all(~known | (code != 8)))
        return seen, code, known, source, self.address[i, code]

    def count(self, name, level, ref):
        a, b, shared, src, spans = self.trace(level)
        v, w, _, z, previous = self.trace(ref)
        mask = np.zeros_like(a, bool)
        if name == "full":
            mask[:] = True
        else:
            mask[np.arange(len(a)), self.leader] = ~shared if name in DEFER else True
        check(int(a.sum()) == int(v.sum()) == int(level.sum()))
        return dict(
            opened=int((level > 0).sum()),
            repeat=int((level - 1).clip(0).sum()),
            max_depth=int(level.max()),
            changed_depth=int((level != ref).sum()),
            different_calls=int((a & ~v).sum()),
            proposal_wins=int((b == 8).sum()),
            proposal_change=int(((b == 8) != (w == 8)).sum()),
            different_source=int((src != z).sum()),
            different_span=int(((src != z) | np.any(spans != previous, axis=1)).sum()),
            leader_bought=int(shared.sum()),
            before=int(mask.sum()) if name not in DEFER else 0,
            compact=int(mask.sum()),
            active_tokens=int((self.widths * mask).sum()),
            question_tokens=int((self.question[:, None] * mask).sum()),
            paid_source_tokens=int((self.widths * a).sum()),
            paid_query_tokens=int((self.question[:, None] * a).sum()),
        )


@dataclass
class Study:
    base: object
    first: np.ndarray
    key: tuple

    @classmethod
    def make(cls, base, d):
        v, x, y, scale, decay = base.setup(index(3, ENTRY))
        check(v.shape == (len(x), 9, 11) and d["bid"].shape == (len(NAMES), len(v)))
        return cls(base, d["bid"], (v, y, scale, decay))

    @property
    def book(self):
        return self.base.book

    def setup(self, i):
        v, y, s, r = self.key
        return v, self.first[i], y, s, r

    def paths(self, i, b):
        return Earlier.paths(self, i, b)

    def allocate(self, i, b):
        v, x, y, s, r = self.setup(i)
        n = len(x)
        depth = Bursts.make(*bids(x, y, s, r)).tally(n, budget(n, b))
        check(depth.sum() == budget(n, b))
        return depth, self.book.aggregate(v[np.arange(n), depth])


def results(stage, study, work, w, counts, panel, anchor, previous, archive):
    n = len(study.book.cluster)
    denom = denominators(study.book.limit)
    scores = []
    pairs = []
    histories = []
    assignments = []
    check(np.array_equal(counts, archive["counts"]))
    prices = archive["programs"][:, :2, 19]
    valid = archive["valid"]
    div = np.where(counts > 0, counts, np.nan)
    ref = (w @ anchor[:, :4]) / div
    for b in BUDGET:
        original, raw = study.allocate(0, b)
        k = "tolerant_overall_" + str(b)
        if k in previous["roles"]:
            j = list(previous["roles"]).index(k)
            check(np.array_equal(previous["values"][j, 0], raw))
        first = None
        for i, name in enumerate(NAMES):
            role = name + "_" + str(b)
            depth, value = study.allocate(i, b)
            old = study.paths(i, b)
            check(np.array_equal(value, old[0]))
            z, expected, d, change = reallocate(study, i, b, w, counts, old)
            actual, bill = z[0]
            if i == 0:
                first = actual
            same = paired(stage, role, i, w, counts, panel, anchor, *z)
            same += extra(same[0], "uniform", actual, expected, counts)
            if i > 0:
                same += extra(same[0], "full", actual, first, counts)
            pairs += same
            y = value.sum(0) / denom
            check(y[6] == b / n)
            gap = max(0.0, max(ref[0] - y[:4]))
            stats = work.count(name, depth, original)
            scores.append(
                dict(
                    stage=stage,
                    kind=name,
                    allowance=b,
                    n=n,
                    **dict(zip(FIELDS, y, strict=True)),
                    deficit=gap,
                    strict=int(gap <= 1e-12),
                    tolerance=int(gap <= 0.01 + 1e-12),
                    strict_ratio=prices[0, 0] / y[6],
                    tol_ratio=prices[0, 1] / y[6],
                    **stats,
                )
            )
            assignments.append(old)
            mixture = next(r for r in same if r["against"] == "mixture")
            rival = envelope(panel, bill / counts[:, 0])[2]
            for t, eps in enumerate((0.0, 0.01)):
                values, flags = packages(
                    ref, actual / div, bill / counts[:, 0], rival, prices[:, t], None, eps
                )
                check(abs(mixture["delta"] - values["gain"][0]) < 1e-9)
                lo, hi = np.quantile(values["ratio"][1:][valid[1:]], [0.025, 0.975])
                histories.append(
                    dict(
                        stage=stage,
                        kind=name,
                        allowance=b,
                        tolerance=eps,
                        observed=values["ratio"][0],
                        lo=lo,
                        hi=hi,
                        draws=len(w) - 1,
                        defined=int(valid.sum() - 1),
                        **{label: int(x[1:][valid[1:]].sum()) for label, x in flags.items()},
                    )
                )
    return dict(limit=study.book.limit, assignments=np.stack(assignments)), scores, pairs, histories
