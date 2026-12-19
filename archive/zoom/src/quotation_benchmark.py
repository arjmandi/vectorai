"""Verify the cost of the best fixed policies and resample them at an adaptive reader's work."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, QUALITY, benchmark, draws, envelope, interval, transforms
from .channel import pack_policy, unpack_policy
from .crossing import summary
from .menu_bound import SCALE, Problem, check
from .verdict_policy import COLLECTIONS, PANELS


@dataclass(frozen=True)
class Comparison:
    readers: tuple
    static: tuple
    earlier: tuple
    repeated: tuple

    @property
    def fixed(self):
        return self.earlier + self.static

    @property
    def current(self):
        return self.readers + self.static

    @property
    def order(self):
        return self.current + self.repeated + self.earlier

    def join(self, data, prior):
        require(
            tuple(data) == self.current and len(set(self.order)) == len(self.order),
            "Missing or repeated method",
        )
        return {**data, **{k: prior[k] for k in self.repeated + self.earlier}}

    def task(self, record, previous):
        section = record["panel"]
        n = sum(PANELS[k] for k in COLLECTIONS[section])
        d = record["counts"]
        require(
            record["names"] == list(self.fixed)
            and record["scale"] == SCALE
            and len(d) == 4
            and d[0] == d[1] == n
            and all(type(x) is int and 0 < x <= n for x in d)
            and previous["panel"] == section
            and previous["counts"] == d
            and previous["names"] == list(self.earlier)
            and previous["scale"] == SCALE
            and record["columns"][: len(self.earlier)] == previous["columns"],
            "Incompatible fixed comparisons",
        )
        for key, row in zip(self.fixed, record["columns"], strict=True):
            depth = int(key[-1])
            require(
                depth in range(9)
                and len(row) == 5
                and all(type(t) is int for t in row)
                and row[0] == n * depth * SCALE
                and all(abs(x) <= v * SCALE for x, v in zip(row[1:], d, strict=True)),
                "Wrong fixed method cost or outcome",
            )
            # The earlier utility readers can choose a different free quotation.
            # Their exact columns are checked against the sealed prior certificate above.
            if depth == 0 and key in self.static:
                require(
                    row == record["columns"][self.fixed.index("retrieval_0")], "Changed free grade"
                )
        require(
            not any(record["columns"][self.fixed.index("retrieval_8")][1:]), "Reference changed"
        )
        return Problem([record["columns"]], tuple(x * SCALE // 100 for x in d))

    def solve(self, counts, columns, previous):
        from .channel_polish import optimize
        from .menu_search import solve

        results = []
        for (panel, parts), prior in zip(COLLECTIONS.items(), previous, strict=True):
            v = prior["columns"] + [
                [sum(columns[p][key][j] for p in parts) for j in range(5)] for key in self.static
            ]
            record = dict(
                panel=panel,
                names=list(self.fixed),
                columns=v,
                scale=SCALE,
                counts=[sum(counts[p][j] for p in parts) for j in range(4)],
            )
            task = self.task(record, prior)
            result, w, mu = solve(task, self.fixed.index("retrieval_8"))
            if not result.exact:
                result, w, mu, _ = optimize(task, w)
            require(result.exact, "Fixed comparison still has a gap")
            results.append({**record, **pack_policy(w, mu)})
        return results

    def audit(self, proofs, previous, data):
        limits = []
        shares = []
        require(tuple(p["panel"] for p in proofs) == tuple(COLLECTIONS), "Missing collection")
        for p, old in zip(proofs, previous, strict=True):
            panel = p["panel"]
            parts = COLLECTIONS[panel]
            weights, prices = unpack_policy(p)
            cert = check(self.task(p, old), weights, prices)
            require(cert.exact, "Nonzero cost gap")
            (mix,) = weights
            d = p["counts"]
            for key, vals in zip(self.fixed, p["columns"], strict=True):
                rows = [r for r in data[key] if r["panel"] in parts]
                counts = [sum(r[k] for r in rows) for k in ("n", "n", "n_late", "n_hard")]
                require(
                    counts == d and vals[0] == sum(r["reads"] for r in rows) * SCALE,
                    "Work totals changed",
                )
                for k, v in zip(QUALITY, vals[1:], strict=True):
                    require(
                        abs(v / SCALE + sum(r[k] for r in rows)) < 1e-8, "Outcome totals changed"
                    )
            limits.append(
                dict(
                    panel=panel,
                    choices=len(self.fixed),
                    active=len(mix),
                    reads=float(cert.high / (SCALE * d[0])),
                    **{
                        k: float(-x / (SCALE * y))
                        for k, x, y in zip(QUALITY, cert.losses, d, strict=True)
                    },
                )
            )
            shares.extend(
                dict(panel=panel, method=self.fixed[i], share=float(v))
                for i, v in sorted(mix.items())
            )
        return dict(limits=limits, shares=shares)

    def totals(self, data, actions, histogram):
        receipts = {(r["panel"], r["method"]): r for r in actions}
        hist = {(r["panel"], r["method"]): r for r in histogram}
        need = {(p, k) for p in PANELS for k in self.current}
        require(
            len(actions) == len(histogram) == len(need) and set(receipts) == set(hist) == need,
            "Missing policy receipts",
        )
        for section, parts in COLLECTIONS.items():
            n = sum(PANELS[p] for p in parts)
            for key in self.current:
                rows = [r for r in data[key] if r["panel"] in parts]
                levels = [sum(int(hist[p, key]["buy" + str(i)]) for p in parts) for i in range(9)]
                details = {
                    k: sum(int(receipts[p, key][k]) for p in parts)
                    for k in (
                        "n",
                        "reads",
                        "tokens",
                        "paid",
                        "first_two",
                        "third",
                        "old_unread",
                        "old_paid",
                        "new",
                        "reordered",
                        "different_set",
                        "changed_steps",
                    )
                }
                require(
                    n == details["n"] == sum(levels) == sum(r["n"] for r in rows)
                    and details["old_unread"] == levels[0]
                    and details["old_paid"] == 0
                    and details["paid"] == details["new"] == sum(levels[1:])
                    and details["first_two"] == sum(levels[2:])
                    and details["third"] == sum(levels[3:])
                    and details["reads"]
                    == sum(i * v for i, v in enumerate(levels))
                    == sum(r["reads"] for r in rows)
                    and details["tokens"] == sum(r["tokens"] for r in rows)
                    and 0
                    <= details["different_set"]
                    <= details["reordered"]
                    <= details["first_two"]
                    and details["reordered"]
                    <= details["changed_steps"]
                    <= details["reads"] - details["paid"],
                    "Service and grade accounting disagree",
                )
                if key in self.static:
                    require(
                        levels[int(key[-1])] == n and details["reordered"] == 0, "Not fixed depth"
                    )
                yield dict(
                    panel=section,
                    method=key,
                    n=n,
                    late_n=int(sum(t["n_late"] for t in rows)),
                    hard_n=int(sum(t["n_hard"] for t in rows)),
                    **summary(rows),
                    **{k: details[k] for k in ("reordered", "different_set", "changed_steps")},
                    **{f"buy{j}": v for j, v in enumerate(levels)},
                )

    def rivals(self, local, parts, replicates):
        w = draws([sum(r["panel"] == p for r in local["retrieval_0"]) for p in parts], replicates)
        scores = {k: transforms(local[k], w, ("f1",))["f1"] for k in self.fixed}
        chosen = {k: transforms(local[k], w, ("f1", "reads")) for k in self.readers + self.repeated}
        for tag, group in (("earlier", self.earlier), ("all", self.fixed)):
            options = [[k for k in group if int(k[-1]) == depth] for depth in range(9)]
            winners = [max(pool, key=lambda k: scores[k][0]) for pool in options]
            frontier = np.column_stack(
                [np.maximum.reduce([scores[k] for k in pool]) for pool in options]
            )
            for key, z in chosen.items():
                optimum, a, b, share = envelope(frontier, z["reads"])
                i = a[0] if share[0] < 1 else b[0]
                j = b[0] if share[0] > 0 else a[0]
                yield dict(
                    method=key,
                    set=tag,
                    reads=z["reads"][0],
                    left=winners[i],
                    right=winners[j],
                    share=share[0] if i != j else 0.0,
                    alternative=optimum[0],
                    **interval(z["f1"] - optimum),
                )

    def report(self, data, replicates=DRAWS):
        require(tuple(data) == self.order, "Incomplete analysis")
        tables = defaultdict(list)
        for section, parts in COLLECTIONS.items():
            view = {k: [r for r in rows if r["panel"] in parts] for k, rows in data.items()}
            for tag, values in zip(
                ("intervals", "envelope", "paired", "decision"),
                benchmark(view, self.order, replicates),
                strict=True,
            ):
                tables[tag].extend(dict(panel=section, **r) for r in values)
            tables["expanded"].extend(
                dict(panel=section, **r) for r in self.rivals(view, parts, replicates)
            )
        return dict(tables)
