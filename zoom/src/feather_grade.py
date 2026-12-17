"""Per-article sums for paired comparisons of unpaid, answer-bearing token predictions."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_record import PANELS as ORIGINAL
from .beacon_stats import draws

COLUMNS = ("em", "f1", "source", "grounded")
COUNTS = ("win", "loss", "tie", "same")
SETS = {n: (n,) for n in ("tune", "check", *ORIGINAL, "test", "adv")}
SETS["pooled"] = ORIGINAL
SAMPLES = ("opening", "correct", "joint")
SEED = 192742
BASE = "equilibrium"


@dataclass(frozen=True)
class Quote:
    coords: np.ndarray
    metrics: np.ndarray

    def valid(self, n):
        c = self.coords
        a = self.metrics
        require(
            c.shape == (n, 3)
            and c.dtype.kind in "iu"
            and (c >= 0).all()
            and (c[:, 0] < 8).all()
            and np.all(c[:, 1] < c[:, 2])
            and a.shape == (n, 4)
            and (a >= 0).all()
            and (a <= 1).all()
            and np.isin(a[:, [0, 2]], [0, 1]).all()
            and np.array_equal(a[:, 3], a[:, 1] * a[:, 2]),
            "Not a scored quotation",
        )
        return self


def article_rows(panel, group, role, quotes, keep):
    n = len(group)
    require(
        group.shape == (n,)
        and n > 0
        and role in SAMPLES
        and BASE in quotes
        and "main" in quotes
        and keep.shape == (n,)
        and keep.dtype == bool
        and keep.any(),
        "Incomplete study",
    )
    names, cluster = np.unique(group, return_inverse=True)
    require(len(names) > 0 and np.isfinite(names).all(), "No source articles")
    treatment = quotes[BASE].valid(n)
    out = {}
    for tag, q in quotes.items():
        q.valid(n)
        d = treatment.metrics[:, 1] - q.metrics[:, 1]
        same = (treatment.coords == q.coords).all(1)
        require(
            np.array_equal(treatment.metrics[same], q.metrics[same]),
            "Different grade at identical quotation",
        )
        if role == "opening":
            require(
                np.array_equal(treatment.coords[:, 0], q.coords[:, 0]), "Opening address changed"
            )
        if role == "correct":
            require(
                q.metrics[keep, 2].all()
                and np.array_equal(treatment.coords[keep, 0], q.coords[keep, 0]),
                "Annotated address missing",
            )
        key = role + "__" + tag
        # A win always refers to the equilibrium reader, regardless of the control listed.
        x = np.column_stack([np.ones(n), q.metrics, d > 0, d < 0, d == 0, same])
        values = np.stack(
            [np.bincount(cluster, weights=v * keep, minlength=len(names)) for v in x.T], axis=1
        )
        out[key] = [
            dict(
                panel=panel,
                method=key,
                article=i,
                **dict(zip(("n", *COLUMNS, *COUNTS), row, strict=True)),
            )
            for i, row in enumerate(values)
        ]
    return out


def checked(rows):
    x = np.array([[r[k] for k in ("article", "n", *COLUMNS, *COUNTS)] for r in rows], float)
    require(
        len(x) > 0
        and np.isfinite(x).all()
        and (x >= 0).all()
        and np.array_equal(x[:, 0], np.arange(len(x))),
        "Article rows are missing or out of order",
    )
    n = x[:, 1]
    require(
        n.sum() > 0
        and np.all(x[:, 2:] <= n[:, None] + 1e-8)
        and np.all(x[:, 5] <= x[:, 3] + 1e-8)
        and np.all(x[:, 5] <= x[:, 4] + 1e-8)
        and np.array_equal(x[:, 6:9].sum(1), n)
        and np.all(x[:, 9] <= x[:, 8]),
        "Impossible totals",
    )
    counts = x[:, [1, 2, 4, 6, 7, 8, 9]]
    require(np.array_equal(counts, np.floor(counts)), "Fractional count")
    return x[:, 1:]


def summarize(entries, panels, ndraws=10000):
    results, paired = [], []
    for label, components in panels.items():
        for role in SAMPLES:
            names = [
                k
                for k in entries
                if k.startswith(role + "__")
                and all(any(r["panel"] == p for r in entries[k]) for p in components)
            ]
            base = role + "__" + BASE
            require(base in names and role + "__main" in names, "Missing trial")
            inputs = {}
            for name in names:
                chunks = []
                for p in components:
                    chunk = [r for r in entries[name] if r["panel"] == p]
                    require(all(t["method"] == name for t in chunk), "Wrong reader")
                    chunks.append(checked(chunk))
                inputs[name] = chunks
            m = [len(t) for t in inputs[base]]
            weights = draws(m, n=ndraws, seed=SEED)
            ref = np.concatenate(inputs[base])
            require(
                np.all(ref[:, 5:7] == 0) and np.array_equal(ref[:, -1], ref[:, 0]),
                "Reference does not agree with itself",
            )
            mass = weights @ ref[:, 0]
            require(np.all(mass > 0), "Empty resample")
            count = int(mass[0])
            for name, blocks in inputs.items():
                x = np.concatenate(blocks)
                require(
                    m == [len(t) for t in blocks] and np.array_equal(ref[:, 0], x[:, 0]),
                    "Mismatched paired groups",
                )
                who = name.split("__", 1)[1]
                row = dict(panel=label, role=role, method=who, n=count, articles=sum(m))
                sums = x.sum(0)
                results.append(dict(**row, **dict(zip(COLUMNS, sums[1:5] / count, strict=True))))
                if name == base:
                    continue
                delta = (weights @ (ref[:, 1:5] - x[:, 1:5])) / mass[:, None]
                effect = dict(**row, **dict(zip(COUNTS, map(int, sums[5:]), strict=True)))
                for k, v in zip(COLUMNS, delta.T, strict=True):
                    lo, hi = np.quantile(v[1:], [0.025, 0.975])
                    effect.update({k: v[0], k + "_lo": lo, k + "_hi": hi})
                paired.append(effect)
    return results, paired
