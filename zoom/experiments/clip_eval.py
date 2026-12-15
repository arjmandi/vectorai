"""Cropped answers, source coverage, a deferred verifier, and an optional first exit."""

import argparse
import json

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS

from .aperture_eval import HOME
from .common import Trial, bootstrap, score, write
from .pointer_eval import population, references

METRICS = [
    "em",
    "f1",
    "hit",
    "grounded",
    "covered",
    "tokens",
    "reads",
    "passages",
    "pointer",
    "probe",
    "fallback",
]


def read(split, tag, job, t):
    with np.load(HOME / f"probe_{tag}_{split}_{job}.npz") as f:
        assert np.array_equal(f["rows"], t.rows)
        item = f["values"]
        origins = f["origins"]
    with np.load(HOME / f"{split}_labels.npz") as f:
        bounds = f["bounds"][t.rows]
    with np.load(HOME / f"{split}_doc.npz") as f:
        ptr = f["ptr"]
        spans = f["slots"]
    merits = []
    for i, (r, v) in enumerate(zip(t.rows, item, strict=True)):
        j, a, b = map(int, v[:3])
        doc = t.ids[i, j]
        text = t.data.docs[doc][a:b]
        em, f1 = score(text, t.data.refs[r])
        hit = t.hit[i, j]
        k = t.hit[i].argmax()
        u, w = origins[i, k]
        left = ptr[t.ids[i, k]]
        shown = False
        if t.hit[i, k] and w > u:
            start, end = spans[left + u, 0], spans[left + w - 1, 1]
            shown = np.any((bounds[i, :, 0] >= start) & (bounds[i, :, 1] <= end))
        lo = ptr[doc]
        a0, a1 = origins[i, j]
        assert a0 < a1 and spans[lo + a0, 0] <= a < b <= spans[lo + a1 - 1, 1]
        merits.append([em, f1, hit, hit * f1, shown])
    return np.array(merits), item


def result(quality, covered, tokens, reads, passages, pointer, probe, fallback):
    return np.column_stack(
        [quality, *np.broadcast_arrays(covered, tokens, reads, passages, pointer, probe, fallback)]
    )


def summarize(tag, v):
    ans = dict(policy=tag, n=len(v))
    ans.update(dict(zip(METRICS, v.mean(0), strict=True)))
    return ans


class Replay:
    def __init__(self, split, tag):
        self.split, self.tag = split, tag
        self.t = t = Trial(split, rows=population(split))
        self.base = {}
        self.cropped = {}
        with np.load(RESULTS / f"pointer_{tag}_{split}.npz") as x:
            assert np.array_equal(x["rows"], t.rows)
            self.pointer = x["accuracy"]
            self.conf = x["stats"][:, 0]
            win = x["winner"]
        with np.load(HOME / f"{split}_labels.npz") as f:
            bounds = f["bounds"][t.rows]
        with np.load(HOME / f"{split}_doc.npz") as f:
            ptr, slots = f["ptr"], f["slots"]
        with np.load(HOME / f"{split}_query.npz") as f:
            width = 381 - np.diff(f["ptr"])[t.rows]
        with np.load(HOME / f"{split}_{tag}_anchors.npz") as f:
            where = f["raw"][t.rows, win, :2].astype(int)
        doc = t.ids[t.i, win]

        def covers_ref(a, b):
            return ((a[:, None] <= bounds[:, :, 0]) & (b[:, None] >= bounds[:, :, 1])).any(axis=1)

        shown = covers_ref(slots[ptr[doc] + where[:, 0], 0], slots[ptr[doc] + where[:, 1] - 1, 1])
        truth = t.data.labels[t.rows]
        last = np.minimum(ptr[truth] + width, ptr[truth + 1]) - 1
        visible = covers_ref(slots[ptr[truth], 0], slots[last, 1])
        for key, (merit, depth, tokens, _) in references(t).items():
            covers = (t.hit.cumsum(1)[t.i, depth - 1] > 0).astype(float) * visible
            self.base[key] = result(merit, covers, tokens, depth, depth, 0.0, 0.0, 1.0)
        self.only = result(
            self.pointer, self.pointer[:, 2] * shown, 0.0 * self.conf, 0.0, 0.0, 1.0, 0.0, 0.0
        )

    def policy(self, job="none", exit_at=0.0, signal="raw", threshold=-100.0, defer="two-1.7"):
        trial = self.t
        back = self.base[defer]
        stop = (self.conf >= exit_at) & (exit_at < 0.0)
        v = back
        if job != "none":
            if job not in self.cropped:
                self.cropped[job] = read(self.split, self.tag, job, trial)
            merit, info = self.cropped[job]
            raw = info[:, 3] - 0.5 * info[:, 4]
            gate = {
                "raw": raw,
                "margin": raw + 0.5 * info[:, 5].clip(0, 5),
                "mass": raw + 3.0 * np.log((info[:, 8] * info[:, 9]).clip(0.01, 1.0)),
                "null": info[:, 3] - info[:, 4],
            }[signal]
            fall = gate < threshold
            quality = np.where(fall[:, None], back[:, :4], merit[:, :4])
            v = result(
                quality,
                np.maximum(merit[:, 4], fall * back[:, 4]),
                info[:, 6] + fall * back[:, 5],
                1.0 + fall * back[:, 6],
                info[:, 7] + fall * back[:, 7],
                0.0,
                1.0,
                fall.astype(float),
            )
        return np.where(stop[:, None], self.only, v)

    def brief(self):
        return [summarize(k, v) for k, v in self.base.items()] + [summarize("pointer", self.only)]


def available(split, tag):
    prefix = f"probe_{tag}_{split}_"
    return sorted(
        p.stem[len(prefix) :] for p in HOME.glob(prefix + "*.npz") if ".temporary." not in p.name
    )


def scan(split, tag, save=True):
    panel = Replay(split, tag)
    options = available(split, tag)
    assert options
    brief = panel.brief()
    table = []
    base = panel.base["fixed8"].mean(0)
    for job in ["none", *options]:
        if job != "none":
            probe = panel.policy(job)
            brief.append(summarize(job, probe))
        for exit_at in [0.0, -0.015, -0.05, -0.10, -0.2, -0.4, -0.7, -1.2, -2.0]:
            for defer in ["two-1.7", "two-1.5", "dual-1.5", "fixed2", "fixed4"]:
                for signal in ["raw", "mass", "margin"] if job != "none" else ["raw"]:
                    for threshold in (
                        [-100, 6, 9, 11, 13, 15, 17, 19, 21] if job != "none" else [-100]
                    ):
                        if (
                            threshold == -100
                            and job != "none"
                            and (defer != "two-1.7" or signal != "raw")
                        ):
                            continue
                        params = dict(
                            job=job,
                            exit_at=exit_at,
                            signal=signal,
                            threshold=threshold,
                            defer=defer,
                        )
                        pred = panel.policy(**params)
                        means = pred.mean(0)
                        table.append(
                            dict(
                                **params,
                                **dict(zip(METRICS, means, strict=True)),
                                delta_f1=means[1] - base[1],
                                delta_hit=means[2] - base[2],
                            )
                        )
    root = f"clip_{tag}_{split}"
    if save:
        write(root + "_summary", brief)
        write(root + "_selection", table)
    for r in brief:
        print(
            r["policy"],
            "f1",
            round(r["f1"], 4),
            "hit",
            round(r["hit"], 4),
            "cover",
            round(r["covered"], 4),
            "tokens",
            round(r["tokens"], 2),
            flush=True,
        )
    data = pd.DataFrame(table)
    data["quality"] = np.minimum(data.delta_f1, data.delta_hit)
    # Proxy cost during planning, never used to claim a service ratio.
    data["proxy"] = data.tokens + 20.0 * data.reads + 16.0 * data.fallback
    policy = {}
    for category, sub in [
        ("all", data),
        ("direct", data[data.job == "none"]),
        ("probe", data[data.exit_at == 0]),
        ("packed", data[data.job.str.startswith("pack")]),
    ]:
        for q in [0.0, 0.005, 0.01, 0.015]:
            use = sub[sub.quality >= -q]
            if not len(use):
                continue
            best = use.sort_values(["proxy", "quality"], ascending=[True, False]).iloc[0].to_dict()
            cfg = {k: best[k] for k in ["job", "exit_at", "signal", "threshold", "defer"]}
            policy[f"{category}_{q}"] = cfg
            print(
                category,
                q,
                cfg,
                *[round(best[k], 5) for k in ["f1", "hit", "tokens", "reads"]],
                flush=True,
            )
    if split == "tune" and save:
        (OUT / f"clip_{tag}.json").write_text(json.dumps(policy, indent=2) + "\n")
    return policy


def check(split, tag):
    panel = Replay(split, tag)
    options = json.loads((OUT / f"clip_{tag}.json").read_text())
    points = dict(panel.base)
    points.update({k: panel.policy(**v) for k, v in options.items()})
    rows = [summarize(k, v) for k, v in points.items()]
    paired = []
    for k in options:
        print(k, *[round(x, 4) for x in points[k].mean(0)], flush=True)
        for control in ["fixed8", "two-1.7", "two-1.5", "dual-1.5"]:
            for col in [1, 2, 3, 5, 6]:
                d, lo, hi = bootstrap(points[k][:, col] - points[control][:, col], panel.t.cluster)
                paired.append(
                    dict(policy=k, baseline=control, metric=METRICS[col], delta=d, lo=lo, hi=hi)
                )
    write(f"clip_{tag}_{split}_frozen", rows)
    write(f"clip_{tag}_{split}_diff", paired)
    np.savez_compressed(RESULTS / f"clip_{tag}_{split}.npz", rows=panel.t.rows, **points)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--partial", action="store_true")
    p.add_argument("jobs", nargs="+", choices=["tune", "check", "test"])
    a = p.parse_args()
    for name in a.jobs:
        if name == "tune":
            scan(name, a.tag, not a.partial)
        else:
            check(name, a.tag)
