"""An address scorer, ordinary fixed depths, their mixtures, and the same learned verifier."""

import json
import sys
from itertools import product

import numpy as np

from src.data import OUT, RESULTS
from src.flow import replay

from .common import bootstrap, hull, write
from .relic_data import books
from .relic_eval import evaluate, loaded

DEPTHS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32)


class Trial:
    def __init__(self, split, tag):
        p, _ = loaded(split)
        self.p = p
        with np.load(RESULTS / f"critical_{tag}_{split}.npz") as f:
            assert np.array_equal(f["rows"], p.rows)
            self.prior = f["prior"]
            self.x = f["logits"]
            self.ids = f["loc"]
            self.length = f["length"]
        assert (np.diff(self.prior, axis=1) <= 0.0).all()
        self.n = len(self.ids)
        self.hit, self.recall, self.f = p.outcome(self.ids, 5)
        self.row = np.arange(self.n)
        self.price = self.length.cumsum(1)

    def decode(self, kind, rate, center=0.0, scale=1.0, depth=32, cap=64.0):
        if kind == "flow":
            change = np.maximum(-cap, -np.logaddexp(0.0, -scale * (self.x.astype("d") - center)))
            win, reads = replay(self.prior, rate * change)
            assert np.array_equal(win, np.argmax(self.prior + rate * change, axis=1))
        elif kind == "fixed":
            s = self.prior[:, :depth] + rate * self.x[:, :depth]
            win = s.argmax(1)
            reads = np.full(self.n, depth)
        elif kind == "gap":
            bound = self.prior[:, 0] - self.prior[:, 1]
            reads = np.where(bound >= center, 1, depth)
            win = np.where(
                np.arange(32) < reads[:, None], self.prior + rate * self.x, -np.inf
            ).argmax(1)
        elif kind == "raw":
            win = self.x[:, :depth].argmax(1)
            reads = np.full(self.n, depth)
        else:
            raise ValueError(kind)
        use = self.row, win
        return dict(
            winner=win,
            coverage=self.hit[use].astype(float),
            recall=self.recall[use],
            f1=self.f[use],
            price=self.price[self.row, reads - 1],
            visits=reads,
            positions=self.ids[use],
        )


def grid():
    for k in DEPTHS:
        for x in [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
            yield dict(kind="fixed", rate=x, depth=k)
    for k in [4, 8, 16, 32]:
        for x in [0.25, 0.5, 1.0, 2.0, 4.0]:
            for c in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
                yield dict(kind="gap", rate=x, depth=k, center=c)
    for w, s, c in product(
        [0.5, 1.0, 2.0, 4.0, 8.0],
        [0.25, 0.5, 1.0, 2.0],
        [-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0, 7.0, 9.0],
    ):
        yield dict(kind="flow", rate=w, scale=s, center=c)


def select(tag):
    study = Trial("val", tag)
    options = list(grid())
    entries = []
    for j, cfg in enumerate(options):
        y = study.decode(**cfg)
        entries.append(
            dict(
                index=j,
                config=json.dumps(cfg),
                kind=cfg["kind"],
                **{k: float(y[k].mean()) for k in ["coverage", "recall", "price", "visits"]},
            )
        )

    def best(s):
        return options[max(s, key=lambda r: (r["coverage"], r["recall"], -r["price"]))["index"]]

    selected = {}
    for d in DEPTHS:
        selected[f"fixed{d}"] = best(
            r for r in entries if r["kind"] == "fixed" and r["visits"] == d
        )
    for k in ["flow", "gap"]:
        for budget in [2, 3, 5, 8, 12, 16, 24, 32]:
            left = [r for r in entries if r["kind"] == k and r["visits"] <= budget]
            if left:
                selected[f"{k}{budget}"] = best(left)
    for d in [1, 8, 32]:
        selected[f"raw{d}"] = dict(kind="raw", rate=1.0, depth=d)
    write(f"critical_{tag}_grid", entries)
    (OUT / f"critical_{tag}.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(tag, "unrestricted", selected["flow32"], "direct", selected["fixed32"], flush=True)


def report(split, tag):
    study = Trial(split, tag)
    cfg = json.loads((OUT / f"critical_{tag}.json").read_text())
    values = {k: study.decode(**v) for k, v in cfg.items()}
    baselines = [f"fixed{d}" for d in DEPTHS]
    table = []
    pairs = []
    for name, y in values.items():
        limit = y["visits"].mean()
        ceiling = study.hit[np.arange(32)[None, :] < y["visits"][:, None]].mean()
        potential = np.where(np.arange(32)[None, :] < y["visits"][:, None], study.hit, False).any(1)
        rec = dict(
            name=name,
            n=study.n,
            **{k: float(y[k].mean()) for k in ["visits", "price", "coverage", "recall", "f1"]},
            available=potential.mean(),
            positive_share=ceiling,
        )
        table.append(rec)
        if name in ["fixed1", "fixed8", "fixed32", "flow3", "flow8", "flow32", "gap8", "raw32"]:
            print(
                tag,
                split,
                name,
                round(limit, 3),
                round(rec["coverage"], 4),
                "possible",
                round(potential.mean(), 4),
                flush=True,
            )
        for ref in ["fixed1", "fixed8", "fixed32", "flow32", "gap8"]:
            if ref not in values:
                continue
            d, lo, hi = bootstrap(y["coverage"] - values[ref]["coverage"], study.p.group)
            pairs.append(
                dict(
                    method=name,
                    control=ref,
                    visits=limit,
                    cost=limit - values[ref]["visits"].mean(),
                    delta=d,
                    lo=lo,
                    hi=hi,
                )
            )
        for cost in ["visits", "price"]:
            x = [values[v][cost].mean() for v in baselines]
            z = [values[v]["coverage"].mean() for v in baselines]
            _, i, j, p = hull(x, z, y[cost].mean() + 1.0e-10)
            other = (
                p * values[baselines[i]]["coverage"] + (1.0 - p) * values[baselines[j]]["coverage"]
            )
            d, lo, hi = bootstrap(y["coverage"] - other, study.p.group)
            target = f"hull_{cost}_{baselines[i]}_{baselines[j]}_{p:.5f}"
            pairs.append(
                dict(
                    method=name,
                    control=target,
                    visits=limit,
                    cost=y[cost].mean() - (p * x[i] + (1.0 - p) * x[j]),
                    delta=d,
                    lo=lo,
                    hi=hi,
                )
            )
    root = f"critical_{tag}_{split}"
    write(root, table)
    write(root + "_difference", pairs)
    if split == "test":
        novels = books()
        stats = []
        scores = {}
        for name, value in values.items():
            terms, _, _ = evaluate(study.p, novels, value["positions"], 5)
            stats.append(dict(method=name, **{k: v.mean() for k, v in terms.items()}))
            scores[name] = terms
        write(root + "_quote", stats)
        np.savez_compressed(
            RESULTS / (root + "_predictions.npz"),
            rows=study.p.rows,
            **{name: value["positions"] for name, value in values.items()},
        )


if __name__ == "__main__":
    for job in sys.argv[2:]:
        assert job in ("select", "val", "test")
        if job == "select":
            select(sys.argv[1])
        else:
            report(job, sys.argv[1])
