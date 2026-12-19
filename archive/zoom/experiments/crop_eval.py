"""Which query-dependent widths beat fixed verification costs with a real reader?"""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS

from .aperture_eval import HOME
from .common import bootstrap, score, write
from .reorder import LABELS, Records

WIDTHS = ["short", "careful", "tight", "w48", "w64", "w80", "w96", "w128"]
METHODS = [
    "fixed1",
    "fixed2",
    "fixed4",
    "fixed8",
    "two-1.35",
    "two-1.5",
    "two-1.7",
    "two-2.0",
    "dual-1.35",
    "dual-1.5",
    "dual-1.7",
    "dual-2.0",
]
GAINS = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
EXITS = [0.0, -0.05, -0.10, -0.18, -0.3, -0.5, -0.7, -1.0]


class Crops(Records):
    def __init__(self, split, tag):
        super().__init__(split, tag)
        self.split, self.tag = split, tag
        self.original = self.t.o, self.t.em, self.t.f1, self.t.support
        self.name = "full"
        self.cfg = {"full": None}
        self.splits = {}
        self.visible = None

    def change(self, job):
        t = self.t
        if self.name == job:
            return
        self.cache.clear()
        if job == "full":
            t.o, t.em, t.f1, t.support = self.original
            self.visible = None
        elif job in self.splits:
            t.o, t.em, t.f1, t.support, self.visible = self.splits[job]
        elif job in WIDTHS:
            with np.load(HOME / f"crop_{self.tag}_{self.split}_{job}.npz") as f:
                assert np.array_equal(f["rows"], t.rows)
                self.cfg[job] = json.loads(f["params"].item())
                t.o = f["values"]
                self.visible = f["origins"]
            assert t.o.shape == (len(t.rows), 8, 8)
            t.em, t.f1 = [np.zeros_like(t.hit) for _ in range(2)]
            for i, j in np.ndindex(t.ids.shape):
                a, b = t.o[i, j, :2].astype(int)
                assert a < b and 1 <= t.o[i, j, 5] <= 30 and t.o[i, j, 6] <= 384
                text = t.data.docs[t.ids[i, j]][a:b]
                t.em[i, j], t.f1[i, j] = score(text, t.data.refs[t.rows[i]])
            t.support = t.hit * t.f1
            self.splits[job] = t.o, t.em, t.f1, t.support, self.visible
        else:
            raise ValueError(job)
        self.name = job

    def review(self, job, **settings):
        self.change(job)
        return self.evaluate(**settings)

    def inputs(self, job):
        self.change(job)
        with np.load(HOME / f"{self.split}_{self.tag}_anchors.npz") as f:
            a = f["raw"][self.t.rows]
        return self.t.p, a, self.conf, self.t.o

    def show(self, job, configs):
        self.change(job)
        points = {k: self.evaluate(**cfg) for k, cfg in configs.items()}
        return [
            dict(job=job, policy=k, **dict(zip(LABELS, z.mean(0), strict=True)))
            for k, z in points.items()
        ]


def scan(tag, subset=None):
    trial = Crops("tune", tag)
    target = trial.base["fixed8"][0].mean(0)
    options = []
    details = []
    compact = json.loads((OUT / f"reorder_{tag}.json").read_text())
    for name in ["full", *(subset or WIDTHS)]:
        trial.change(name)
        details.extend(trial.show(name, compact))
        for gain, kind, cut in product(GAINS, METHODS, EXITS):
            z = trial.evaluate(gain, kind, cut)
            means = z.mean(0)
            gap = min(means[1] - target[1], means[2] - target[2])
            options.append(
                dict(
                    job=name,
                    gain=gain,
                    defer=kind,
                    exit_at=cut,
                    **dict(zip(LABELS, means, strict=True)),
                    gap=gap,
                )
            )
        group = pd.DataFrame(options)
        ok = group[(group.job == name) & (group.gap >= -0.01)]
        if len(ok):
            v = ok.sort_values(["tokens", "gap"], ascending=[True, False]).iloc[0].to_dict()
            print(name, v, flush=True)
        else:
            print(name, "largest gap", group[group.job == name].gap.max(), flush=True)
    s = pd.DataFrame(options)
    s["cost"] = s.tokens + 20.0 * s.reads + 16 * (1 - s.pointer)
    w = s.job.str.startswith("w")
    c = (s.job != "full") & ~w
    mixed = s.defer.str.startswith("two")
    selected = {}
    for mode, candidates in [
        ("width", s[w]),
        ("adaptive", s[c]),
        ("all", s),
        ("flow", s[c & mixed]),
        ("simple", s[c & ~mixed]),
        ("no_exit", s[c & (s.exit_at == 0)]),
        ("full", s[s.job == "full"]),
    ]:
        for tol in (0.0, 0.005, 0.01, 0.015):
            subset0 = candidates[candidates.gap >= -tol].sort_values(
                ["cost", "gap"], ascending=[True, False]
            )
            if not len(subset0):
                continue
            v = subset0.iloc[0].to_dict()
            key = f"{mode}_{tol}"
            fields = {k: v[k] for k in ["job", "gain", "defer", "exit_at"]}
            selected[key] = fields
            print(
                key, fields, *[round(v[k], 4) for k in ["f1", "hit", "reads", "tokens"]], flush=True
            )
    if subset is not None:
        return
    write(f"crop_{tag}_grid", options)
    write(f"crop_{tag}_transfer", details)
    (OUT / f"crop_{tag}.json").write_text(json.dumps(selected, indent=2) + "\n")
    (OUT / f"crop_{tag}_settings.json").write_text(json.dumps(trial.cfg, indent=2) + "\n")
    jobs = sorted(
        {v["job"] for v in selected.values()} | {"short", "careful", "w96", "w64"} - {"full"}
    )
    print("Jobs", " ".join(k for k in jobs if k != "full"), flush=True)


def report(split, tag):
    trial = Crops(split, tag)
    options = json.loads((OUT / f"crop_{tag}.json").read_text())
    defaults = json.loads((OUT / f"reorder_{tag}.json").read_text())
    settings = json.loads((OUT / f"crop_{tag}_settings.json").read_text())
    base = trial.brief()
    results = {**base, "only": trial.direct}
    for k in ["mixed_0.0", "direct_0.0", "mixed_0.01", "direct_0.01", "prior_0.0"]:
        results["uncut_" + k] = trial.review("full", **defaults[k])
    for key, cfg in options.items():
        results[key] = trial.review(**cfg)
        assert trial.cfg[cfg["job"]] == settings[cfg["job"]]
    groups = {v["job"] for v in options.values()} | {"short", "careful", "w96", "w64", "full"}
    transfer = []
    for job in sorted(groups):
        transfer.extend(trial.show(job, defaults))
    write(f"crop_{tag}_{split}_transfer", transfer)
    table = []
    diffs = []
    late = trial.t.hit[:, 4:].any(1)
    for k, v in results.items():
        table.append(
            dict(
                method=k,
                n=len(v),
                **dict(zip(LABELS, v.mean(0), strict=True)),
                late_n=late.sum(),
                late_hit=v[late, 2].mean(),
            )
        )
        print(k, *[round(x, 4) for x in v.mean(0)], round(v[late, 2].mean(), 4), flush=True)
        for ctrl in [
            "fixed8",
            "dual-1.5",
            "two-1.7",
            "uncut_direct_0.01",
            "uncut_mixed_0.0",
            "width_0.01",
        ]:
            if ctrl not in results or ctrl == k:
                continue
            for j in [1, 2, 3, 4, 5]:
                q, lo, hi = bootstrap(v[:, j] - results[ctrl][:, j], trial.t.cluster)
                diffs.append(dict(method=k, control=ctrl, metric=LABELS[j], delta=q, lo=lo, hi=hi))
    write(f"crop_{tag}_{split}", table)
    write(f"crop_{tag}_{split}_diff", diffs)
    np.savez_compressed(RESULTS / f"crop_{tag}_{split}.npz", rows=trial.t.rows, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--partial", nargs="+", choices=WIDTHS)
    p.add_argument("jobs", nargs="+", choices=["select", "tune", "check", "test", "adv"])
    a = p.parse_args()
    for task in a.jobs:
        if task == "select":
            scan(a.tag, a.partial)
        else:
            report(task, a.tag)
