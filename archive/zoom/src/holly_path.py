"""Independent enumeration of all nested decisions and audit of adaptive measurement."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .guten import check
from .holly import Sheet, legal, mass, menu
from .holly_upper import sharp
from .native import extension


@dataclass(frozen=True)
class Mini:
    runs: tuple
    active: np.ndarray
    paths: np.ndarray
    solver: object
    native: tuple

    @classmethod
    def make(cls, lengths, budgets, offers=None):
        """Passages are separated even when adjacent on the word-number axis."""
        n = sum(lengths)
        check(1 <= n <= 10 and min(lengths) > 0 and len(budgets) == 3)
        check(tuple(sorted(budgets)) == budgets and budgets[0] >= 0)
        if offers is None:
            offers = sorted((x for x in range(1 << n) if x.bit_count() <= budgets[-1]))
        check(len(offers) == len(set(offers)) and all(0 <= x < 1 << n for x in offers))
        run = {}
        v = np.asarray(offers, dtype="i8")
        offset = 0
        for j, h in enumerate(lengths):
            pairs, on = menu(h)
            mask = (v >> offset) & ((1 << h) - 1)
            for i, (a, b) in enumerate(pairs):
                column = on[mask, i]
                if column.any():
                    run[j, a, b] = column
            offset += h
        matrix = np.array(list(run.values()), "i8").reshape(len(run), len(v)).T
        words = np.array([i.bit_count() for i in offers])
        sub = (v[:, None] & v[None, :]) == v[:, None]
        allowed = words[None, :] <= np.array(budgets)[:, None]
        check(allowed[-1].all() and allowed[0].any())
        paths = np.asarray(
            [
                (i, j, k)
                for i in np.flatnonzero(allowed[0])
                for j in np.flatnonzero(allowed[1] & sub[i])
                for k in np.flatnonzero(sub[j])
            ],
            "i",
        )
        params = (
            [np.flatnonzero(row).tolist() for row in matrix],
            [r[0] for r in run],
            allowed.astype("i").tolist(),
            sub.astype("i").tolist(),
        )
        solver = extension("holly_path").Menu(*params)
        return cls(tuple(run), matrix, paths, solver, params)

    def brute(self, values):
        check(values.shape == (3, len(self.active)))
        totals = values[np.arange(3)[None, :], self.paths].sum(axis=1)
        choice = int(np.argmax(totals))
        top = int(totals[choice])
        return self.paths[choice].tolist(), top - int(np.partition(totals, -2)[-2]) if len(
            totals
        ) > 1 else -1

    def know(self, laws, width, step):
        sheets = [Sheet.write(p, step, width) for p in laws]
        total = [int(p.sum()) for p in laws]
        full = [mass(p) for p in laws]
        exact = [int(full[j][a, b]) for j, a, b in self.runs]
        old = [sheets[j].bounds(a, b) for j, a, b in self.runs]
        new = [sharp(sheets[j], width, a, b) for j, a, b in self.runs]
        naive = [(0, total[j]) for j, _, _ in self.runs]
        return total, exact, naive, old, new

    def measure(self, caps, exact, starting, d, cancel):
        low = [x[0] for x in starting]
        high = [x[1] for x in starting]
        observed = []

        def value(k):
            check(k not in observed and low[k] < high[k])
            observed.append(k)
            return exact[k]

        path, rounds, tests, early, unresolved, used, reused, keys, route = self.solver.search(
            caps, low, high, d, cancel, value
        )
        check(len(route) == rounds + 1 and keys == observed and len(keys) <= unresolved)
        check(rounds <= len(keys) and reused <= used)
        values = (self.active @ np.array(exact, "i8")) // d
        scores = np.tile(values, (3, 1))
        gold, margin = self.brute(scores)
        check(path == gold and self.solver.best(scores.tolist()) == (gold, margin))
        check(route[-1] == path)
        return (
            dict(
                rounds=rounds,
                tests=tests,
                extra_exit=early,
                unresolved=unresolved,
                used=used,
                reused=reused,
                measurements=len(keys),
                initial=int(not keys),
                ties=int(margin == 0),
                wrong=int(path != gold),
            ),
            route,
            keys,
        )


def example(n, width, weight=4, d=2, steps=(8, 4, 2, 1)):
    check(1 <= n <= 5 and 1 <= width <= n and 0 <= weight <= 5 and d >= 1)
    budgets = (max(1, n // 3), max(1, 2 * n // 3), n)
    z = Mini.make((n,), budgets)
    keys = [("empty", 0)] + list(product(("basic", "ordered", "shared"), steps))
    counts = {k: dict(laws=0, maximum=0, benefited=0, saved=0) for k in keys}
    for p in legal(n, width, weight):
        for step in steps:
            cap, truth, null, basic, both = z.know([p], width, step)
            pairs = [("basic", basic), ("ordered", both), ("shared", both)]
            if step == steps[0]:
                pairs.insert(0, ("empty", null))
            for name, bounds in pairs:
                data, route, taken = z.measure(cap, truth, bounds, d, name == "shared")
                if step == 1 and name != "empty":
                    check(data["initial"] == 1 and data["unresolved"] == 0)
                c = counts[name, 0 if name == "empty" else step]
                c["laws"] += 1
                c["maximum"] = max(c["maximum"], data["rounds"])
                for k, v in data.items():
                    c[k] = c.get(k, 0) + v
                if name == "ordered":
                    baseline = taken, route
                if name == "shared":
                    old, history = baseline
                    check(old[: len(taken)] == taken and history[: len(route)] == route)
                    c["saved"] += len(old) - len(taken)
                    c["benefited"] += int(len(old) > len(taken))
    return [
        dict(
            words=n,
            width=width,
            weight=weight,
            divisor=d,
            short=budgets[0],
            middle=budgets[1],
            long=budgets[2],
            views=len(z.active),
            runs=len(z.runs),
            triples=len(z.paths),
            strategy=k,
            step=s,
            **v,
        )
        for (k, s), v in counts.items()
    ]
