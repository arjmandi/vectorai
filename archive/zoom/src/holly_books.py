"""Separate exact on-demand evaluation from the cost of constructing a boundary record."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .acacia_flow import Q
from .acacia_path import Market
from .guten import check
from .native import extension

HEADS = ("aligned_transport_e12_l1", "aligned_endpoints_e12_l1", "raw_scaled_e12_l1")
MODES = ("endpoints", "scaled", "transport")
WHOLE = 1000000
STEPS = (WHOLE, 224, 56, 14, 2, 1)
RULES = ("basic", "ordered", "shared")
LEVELS = (("exact", 1),) + tuple(
    (t, d) for t in ("lower", "upper", "basic_lower", "basic_upper") for d in STEPS[:-1]
)
METHODS = tuple(f"{k}__{t}_{d}" for k in HEADS for t, d in LEVELS)


def geometry(views, anchor, ptr):
    """Split at passage boundaries, preserving all words in the display itself."""
    check(len(ptr) == len(anchor) + 1 and ptr[0] == 0 and np.all(np.diff(ptr) > 0))
    windows = tuple((int(a), int(a + n)) for a, n in zip(anchor, np.diff(ptr), strict=True))
    ordered = sorted(windows)
    check(all(0 <= a < b for a, b in ordered))
    check(all(x[1] <= y[0] for x, y in zip(ordered[:-1], ordered[1:], strict=True)))
    split = []
    for v in views:
        check(all(0 <= a < b for a, b in v))
        # Touching runs must already have been merged on the physical axis.
        check(all(x[1] < y[0] for x, y in zip(v[:-1], v[1:], strict=True)))
        split.append(
            tuple(
                (k, max(a, lft) - a, min(b, r) - a)
                for k, (a, b) in enumerate(windows)
                for lft, r in v
                if lft < b and a < r
            )
        )
    runs = tuple(sorted({q for v in split for q in v}))
    names = {q: i for i, q in enumerate(runs)}
    groups = [[names[q] for q in r] for r in split]
    return runs, groups


@dataclass(frozen=True)
class Case:
    views: tuple
    runs: tuple
    groups: list
    market: Market
    reader: object
    seconds: float

    @classmethod
    def make(cls, slots, anchor, ptr):
        begin = clock()
        views = tuple(sorted({p for path in slots for p in path}))
        runs, groups = geometry(views, anchor, ptr)
        m = Market.make(views)
        native = extension("holly_books").Books(
            runs,
            groups,
            [k for k, _, _ in runs],
            m.allow.astype("B").tolist(),
            m.smaller.astype("B").tolist(),
        )
        return cls(views, runs, groups, m, native, clock() - begin)

    def verify(self, paths):
        check(paths.ndim == 2 and paths.shape[1] == 3)
        check(paths.min() >= 0 and paths.max() < len(self.views))
        m = self.market
        check(m.allow[np.arange(3)[None, :], paths].all())
        check(
            m.smaller[paths[:, 0], paths[:, 1]].all() and m.smaller[paths[:, 1], paths[:, 2]].all()
        )
        return paths

    def solve(self, mode, columns, ptr, bias, length, logz, prob, turn):
        # Rotate methods to avoid always giving one resolution a warm CPU.
        steps = np.roll(STEPS, turn % len(STEPS))
        top, scores, path, entries = self.reader.measure(
            columns,
            ptr.tolist(),
            bias,
            length,
            logz,
            MODES.index(mode),
            prob,
            steps.tolist(),
            int(turn),
        )
        check(top["runs"] == len(self.runs) and top["views"] == len(self.views))
        check(top["sweep_atoms"] <= min(top["possible"], top["separate_atoms"]))
        scores = np.array(scores, "i8")
        check(0 <= scores.min() and scores.max() <= Q)
        policy, gap = self.market.choose(scores)
        check(policy[2].tolist() == path and gap[-1] == top["margin"])
        bank = {(v["rule"], v["step"]): (v, a, b, p) for v, a, b, p in entries}
        check(len(bank) == len(entries) == 1 + len(STEPS) * 3)
        choices = {("exact", 1): path}
        rows = [bank["empty", 0][0]]
        last = None
        for d in STEPS:
            basic, l0, u0, _ = bank["basic", d]
            both, l1, u1, base = bank["ordered", d]
            extra, l2, u2, keys = bank["shared", d]
            check(keys == base[: len(keys)] and l1 == l2 and u1 == u2)
            check(both["spread"] <= basic["spread"] and both["unresolved"] <= basic["unresolved"])
            check(extra["purchased"] <= both["purchased"] and extra["rounds"] <= both["rounds"])
            if last is not None:
                check(both["spread"] <= last["spread"] and both["unresolved"] <= last["unresolved"])
            last = both
            rows.extend([basic, both, extra])
            if d == 1:
                check(l0 == u0 == l1 == u1 == path and both["spread"] == 0)
            else:
                choices.update(
                    {
                        ("lower", d): l1,
                        ("upper", d): u1,
                        ("basic_lower", d): l0,
                        ("basic_upper", d): u0,
                    }
                )
        check(all(t["wrong"] == 0 and t["initial"] == int(t["purchased"] == 0) for t in rows))
        check(len(choices) == len(LEVELS))
        actions = self.verify(np.asarray([choices[k] for k in LEVELS], "i"))
        return top, rows, actions, scores
