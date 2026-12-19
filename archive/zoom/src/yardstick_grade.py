"""Exact fixed menus reconstructed from article counts. No question identifiers are required."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, QUALITY, draws, envelope, interval, transforms
from .channel import pack_policy, unpack_policy
from .menu_bound import SCALE, Problem, check
from .overtake_trial import BENCH
from .verdict_policy import COLLECTIONS, PANELS
from .yardstick import BASE, CONFIG, DEPTH, EXTRA, NAMES


def intact(counts, table):
    require(
        counts.ndim == 2
        and counts.dtype == table.dtype == np.int64
        and counts.shape[1] == 4
        and table.shape == (len(counts), len(EXTRA), 7)
        and 0 < len(counts) <= 1024
        and counts.min() >= 0
        and counts.max() <= 10570
        and (counts[:, 0] > 0).all()
        and (counts[:, 0] == counts[:, 1]).all()
        and (counts[:, 2:] <= counts[:, 0, None]).all()
        and 0 < counts[:, 0].sum() <= 30000,
        "Article counts",
    )
    require(
        table.min() >= 0 and (table[:, :, 2] <= counts[:, 1, None]).all(), "Invalid source total"
    )
    for pos, col in ((0, 0), (2, 3), (3, 5)):
        bound = counts[:, pos, None] * BASE
        a, b = table[:, :, col], table[:, :, col + 1]
        require(
            (a <= bound).all()
            and (b <= bound).all()
            and (a + b // BASE <= bound).all()
            and ((a + b // BASE < bound) | (b % BASE == 0)).all(),
            "Invalid grade",
        )
    for ids in (np.flatnonzero(DEPTH == 0), [i for i, t in enumerate(CONFIG) if t[-2:] == (0, 8)]):
        require((table[:, ids] == table[:, ids[:1]]).all(), "Different shared outcomes")
    return counts, table


def totals(values):
    def combine(k):
        return (int(values[k]) * BASE + int(values[k + 1])) * 10000

    return (combine(0), int(values[2]) * SCALE, combine(3), combine(5))


def columns(data, counts):
    n = counts[0]
    scores = [totals(t) for t in data.sum(0)]
    ref = scores[8]
    records = []
    for depth, observed in zip(DEPTH, scores, strict=True):
        records.append(
            [n * int(depth) * SCALE, *[a - b for a, b in zip(ref, observed, strict=True)]]
        )
    return records


def exact_score(table):
    return np.ldexp(table[:, :, 0].astype(float) + np.ldexp(table[:, :, 1].astype(float), -48), -48)


@dataclass
class Panel:
    name: str
    counts: list
    table: object
    controls: dict
    prior: dict

    @classmethod
    def from_store(cls, section, archive, prior, controls):
        panels = COLLECTIONS[section]
        counts, table = intact(
            np.concatenate([archive[k + "_counts"] for k in panels]),
            np.concatenate([archive[k + "_table"] for k in panels]),
        )
        n = [r for r in controls["retrieval_8"] if r["panel"] in panels]
        require(
            np.array_equal(
                counts,
                np.asarray(
                    [[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in n], dtype=np.int64
                ),
            )
            and np.max(np.abs(exact_score(table[:, 8:9])[:, 0] - np.asarray([r["f1"] for r in n])))
            < 1e-10,
            "Unpaired reference",
        )
        d = counts.sum(0).tolist()
        old = next(r for r in prior if r["panel"] == section)
        require(
            old["names"] == list(BENCH)
            and old["scale"] == SCALE
            and old["counts"] == d
            and d[0] == sum(PANELS[k] for k in panels),
            "Changed old controls",
        )
        items = {k: [r for r in controls[k] if r["panel"] in panels] for k in BENCH}
        return cls(section, d, table, items, old)

    def task(self, anchor):
        data = columns(self.table, self.counts)
        previous = self.prior["columns"]
        for label, j in (("plain", 0), ("bonus", anchor.tilt)):
            for k in range(9):
                idx = CONFIG.index((anchor.view, anchor.u, anchor.v, j, k))
                require(
                    data[idx] == previous[BENCH.index(f"nearest_{label}_{k}")],
                    "Earlier fixed outcomes changed",
                )
        return Problem([previous + data], tuple(x * SCALE // 100 for x in self.counts))

    def solve(self, task):
        from .channel_polish import optimize
        from .menu_search import solve

        result, w, prices = solve(task, NAMES.index("retrieval_8"))
        if not result.exact:
            result, w, prices, _ = optimize(task, w)
        require(result.exact, "Nonzero fixed gap")
        return dict(panel=self.name, **pack_policy(w, prices))

    def audit(self, task, record):
        require(record["panel"] == self.name, "Mismatched proof")
        w, prices = unpack_policy(record)
        cert = check(task, w, prices)
        before = check(Problem([self.prior["columns"]], task.budget), *unpack_policy(self.prior))
        require(cert.exact and before.exact and cert.high <= before.high, "Invalid minimum")
        (mix,) = w
        unit = self.counts[0] * SCALE
        limit = dict(
            panel=self.name,
            candidates=len(NAMES),
            active=len(mix),
            earlier=float(before.high / unit),
            reads=float(cert.high / unit),
            reduction=float((before.high - cert.high) / unit),
            **{
                k: float(-q / (n * SCALE))
                for k, q, n in zip(QUALITY, cert.losses, self.counts, strict=True)
            },
        )
        shares = [
            dict(panel=self.name, method=NAMES[i], share=float(v)) for i, v in sorted(mix.items())
        ]
        return limit, shares

    def scores(self, replicates=DRAWS):
        """Maximize within each depth separately at every draw, before interpolating."""
        group_sizes = [
            sum(t["panel"] == p for t in self.controls["retrieval_8"])
            for p in COLLECTIONS[self.name]
        ]
        w = draws(group_sizes, replicates)
        n = w @ np.array([r["n"] for r in self.controls["retrieval_8"]])
        old = {k: transforms(self.controls[k], w, ("f1",))["f1"] for k in BENCH}
        groups = exact_score(self.table)
        winners = []
        best = []
        diagnostics = []
        for k in range(9):
            use = [key for key in BENCH if int(key[-1]) == k]
            ids = np.flatnonzero(DEPTH == k)
            options = use + [EXTRA[j] for j in ids]
            one = np.column_stack([old[key] for key in use])
            prior = one.max(1)
            new = (w @ groups[:, ids]) / n[:, None]
            matrix = np.column_stack((one, new))
            ix = matrix.argmax(1)
            largest = matrix[np.arange(len(ix)), ix]
            require((largest >= prior).all(), "Larger menu was worse")
            winners.append(options[ix[0]])
            best.append(largest)
            diagnostics.append(
                dict(
                    panel=self.name,
                    depth=k,
                    before=len(use),
                    after=len(options),
                    method=winners[-1],
                    previous=prior[0],
                    f1=largest[0],
                    improved=int(np.sum(largest[1:] > prior[1:] + 1e-12)),
                    draws=replicates,
                )
            )
        return w, winners, np.column_stack(best), diagnostics

    def compare(self, inputs, forecasts, previous):
        w, winners, values = inputs
        parts = COLLECTIONS[self.name]
        for key, items in forecasts.items():
            local = [t for t in items if t["panel"] in parts]
            require(
                [(t["panel"], t["article"], t["n"]) for t in local]
                == [(t["panel"], t["article"], t["n"]) for t in self.controls["retrieval_8"]],
                "Unpaired reader",
            )
            row = transforms(local, w, ("f1", "reads"))
            optimum, a, b, share = envelope(values, row["reads"])
            i = a[0] if share[0] < 1 else b[0]
            j = b[0] if share[0] > 0 else a[0]
            old = float(previous[self.name, key]["alternative"])
            require(optimum[0] >= old - 1e-12, "Incorrect fixed upper frontier")
            yield dict(
                panel=self.name,
                method=key,
                reads=row["reads"][0],
                left=winners[i],
                right=winners[j],
                share=share[0] if i != j else 0.0,
                old=old,
                alternative=optimum[0],
                **interval(row["f1"] - optimum),
            )
