"""Use low-cost token locations for addressing, selective answering, and reordering."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.flow import penalty, replay
from src.read import LENGTH

from .common import Trial, bootstrap, write
from .pointer_eval import population, references

LABELS = ["em", "f1", "hit", "grounded", "reads", "tokens", "pointer"]


def read(t, raw, settings):
    gain = settings["gain"]
    b = t.p + gain * raw
    order = np.argsort(-b, 1, kind="stable")
    prior = np.take_along_axis(b, order, axis=1)
    o = t.o[t.i[:, None], order]
    kind = settings["defer"]
    if kind.startswith("fixed"):
        depth = int(kind[-1])
        w = (prior[:, :depth] + 1.5 * (o[:, :depth, 2] - 0.5 * o[:, :depth, 3])).argmax(1)
        n = np.full(len(w), depth)
    else:
        cfg = json.loads((OUT / "bounded.json").read_text())[kind]
        if cfg["kind"] == "two":
            w, n = replay(
                prior,
                np.maximum(-cfg["limit"], penalty(o, cfg["scale"], cfg["center"], cfg["null"])),
            )
        elif cfg["kind"] == "dual":
            v = o[:, :, 2] - 0.5 * o[:, :, 3]
            n = 1 + (np.maximum.accumulate(v, 1)[:, :-1] < cfg["conf"]).sum(1)
            n = np.where(prior[:, 0] - prior[:, 1] >= cfg["gap"], 1, np.minimum(n, cfg["maxdepth"]))
            w = np.where(np.arange(8) < n[:, None], prior + 1.5 * v, -np.inf).argmax(1)
        else:
            raise ValueError(kind)
    loc = order[t.i, w]
    assert np.all(w < n)
    price = o[:, :, LENGTH].cumsum(1)[t.i, n - 1]
    return np.column_stack(
        [a[t.i, loc] for a in (t.em, t.f1, t.hit, t.support)] + [n, price, np.zeros(len(n))]
    )


class Records:
    def __init__(self, split, tag):
        from .aperture_eval import HOME

        self.t = t = Trial(split, rows=population(split))
        self.base = references(t)
        with np.load(RESULTS / f"pointer_{tag}_{split}.npz") as f:
            assert np.array_equal(f["rows"], t.rows)
            self.conf = f["stats"][:, 0]
            self.direct = np.column_stack(
                [f["accuracy"], np.zeros((len(self.conf), 2)), np.ones(len(self.conf))]
            )
        with np.load(HOME / f"{split}_posterior_{tag}.npz") as a:
            self.raw = a["evidence"][t.rows]
        self.cache = {}

    def evaluate(self, gain, defer, exit_at):
        key = gain, defer
        if key not in self.cache:
            self.cache[key] = read(self.t, self.raw, dict(gain=gain, defer=defer))
        return np.where((self.conf < exit_at)[:, None], self.cache[key], self.direct)

    def brief(self):
        return {
            name: np.column_stack([v, n, k, np.zeros(len(n))])
            for name, (v, n, k, _) in self.base.items()
        }


def select(tag):
    panel = Records("tune", tag)
    options = []
    names = [
        "fixed1",
        "fixed2",
        "fixed4",
        "two-1.35",
        "two-1.5",
        "two-1.7",
        "two-2.0",
        "two-2.5",
        "dual-1.35",
        "dual-1.5",
        "dual-1.7",
        "dual-2.0",
    ]
    for gain, kind, cut in product(
        [0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
        names,
        [0.0, -0.015, -0.03, -0.05, -0.10, -0.18, -0.3, -0.5, -0.7, -1.0, -1.5, -2.0, -3.0],
    ):
        z = panel.evaluate(gain, kind, cut)
        reference = panel.base["fixed8"][0].mean(0)
        means = z.mean(0)
        gap = min(means[1] - reference[1], means[2] - reference[2])
        options.append(
            dict(
                gain=gain, defer=kind, exit_at=cut, **dict(zip(LABELS, means, strict=True)), gap=gap
            )
        )
    write(f"reorder_{tag}_select", options)
    d = pd.DataFrame(options)
    d["cost"] = d.tokens + 20.0 * d.reads + 16.0 * (1.0 - d.pointer)
    selected = {}
    for mode, candidates in [
        ("mixed", d[d.defer.str.startswith("two")]),
        ("direct", d[~d.defer.str.startswith("two")]),
        ("prior", d[d.exit_at == 0]),
        ("skip", d[d.gain == 0]),
    ]:
        for tol in (0.0, 0.005, 0.01, 0.015):
            subset = candidates[candidates.gap >= -tol].sort_values(
                ["cost", "gap"], ascending=[True, False]
            )
            if not len(subset):
                continue
            v = subset.iloc[0].to_dict()
            selected[f"{mode}_{tol}"] = {k: v[k] for k in ["gain", "defer", "exit_at"]}
    (OUT / f"reorder_{tag}.json").write_text(json.dumps(selected, indent=2) + "\n")


def assess(name, tag):
    g = Records(name, tag)
    cfg = json.loads((OUT / f"reorder_{tag}.json").read_text())
    fixed = g.brief()
    results = {**fixed, "only": g.direct, **{k: g.evaluate(**v) for k, v in cfg.items()}}
    for key in ["fixed1", "fixed2", "fixed4", "two-1.5", "two-1.7", "dual-1.5"]:
        assert np.allclose(fixed[key], g.evaluate(0.0, key, 0.0))
    t = g.t
    late = (t.hit[:, 4:] > 0).any(1)
    data = []
    rows = []
    for k, target in results.items():
        data.append(
            dict(
                method=k,
                n=len(t.rows),
                **dict(zip(LABELS, target.mean(0), strict=True)),
                late_n=late.sum(),
                late_hit=target[late, 2].mean(),
            )
        )
        print(
            name,
            k,
            *[round(x, 4) for x in target.mean(0)],
            round(target[late, 2].mean(), 4),
            flush=True,
        )
        for ctrl in ["fixed8", "dual-1.5", "two-1.7"]:
            for j in [1, 2, 3, 4, 5]:
                q, lo, hi = bootstrap(target[:, j] - fixed[ctrl][:, j], t.cluster)
                rows.append(dict(method=k, control=ctrl, metric=LABELS[j], delta=q, lo=lo, hi=hi))
    write(f"reorder_{tag}_{name}", data)
    write(f"reorder_{tag}_{name}_diff", rows)
    np.savez_compressed(RESULTS / f"reorder_{tag}_{name}.npz", rows=t.rows, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("actions", nargs="+", choices=["select", "tune", "check", "test"])
    a = p.parse_args()
    for task in a.actions:
        if task == "select":
            select(a.tag)
        else:
            assess(task, a.tag)
