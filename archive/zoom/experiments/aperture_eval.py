"""Untimed checks of predicted mass, true coverage and the cost of the first passage."""

import argparse
import time

import numpy as np
from scipy.special import expit

from src.data import CACHE, RESULTS, squad
from src.windows import Windows, positive

from .common import bootstrap, write

HOME = CACHE / "aperture"
WIDTHS = [32, 48, 64, 96, 128, 192]


def timings(z):
    return [float(v) for v in [np.mean(z), np.median(z), np.quantile(z, 0.95)]]


class Data:
    def __init__(self, name, tag):
        self.split = name
        with np.load(HOME / f"{name}_posterior_{tag}.npz") as f:
            self.ids = f["ids"]
            self.mass = f["mass"]
            self.logit = f["logit"]
            self.ptr = f["ptr"]
            self.evidence = f["evidence"]
        with np.load(CACHE / f"{name}-rank.npz") as f:
            assert np.array_equal(f["prior"][:, :8], self.ids)
            self.prior = f["b"][:, :8]
        with np.load(HOME / f"{name}_doc.npz") as f:
            self.doc = f["ids"]
            self.dp = f["ptr"]
            self.spans = f["slots"]
        with np.load(HOME / f"{name}_query.npz") as f:
            self.text = f["ids"]
            self.qp = f["ptr"]
        self.N, self.K = self.ids.shape
        self.lengths = np.diff(self.dp)
        self.limit = self.lengths[self.ids]
        assert np.array_equal(self.limit, np.diff(self.ptr).reshape(self.ids.shape))

    def gather(self, row, rank):
        pos = row * self.K + rank
        lo, hi = self.ptr[pos : pos + 2]
        return self.mass[lo:hi], self.logit[lo:hi].astype("f")

    def tokens(self, row, rank):
        doc = self.ids[row, rank]
        return (
            self.text[self.qp[row] : self.qp[row + 1]],
            self.doc[self.dp[doc] : self.dp[doc + 1]],
        )

    def targets(self):
        with np.load(HOME / f"{self.split}_labels.npz") as s:
            self.truth = s["labels"]
            self.target = s["bounds"]
        self.actual = self.ids == self.truth[:, None]
        self.group = squad(self.split).cluster

    def covered(self, row, doc, left, right):
        begin = self.spans[self.dp[doc] + left, 0]
        end = self.spans[self.dp[doc] + right - 1, 1]
        x = self.target[row]
        return (doc == self.truth[row]) & np.any((x[:, 0] >= begin) & (x[:, 1] <= end))


def text_signal(q, doc):
    # Repeated query tokens receive less weight than rare ones.
    words, count = np.unique(doc, return_counts=True)
    score = np.isin(doc, q[q > 1037]) / np.sqrt(count[np.searchsorted(words, doc)])
    return score / score.sum() if score.sum() else np.full(len(doc), 1.0 / len(doc))


def screen(split, tag, n=0):
    data = Data(split, tag)
    data.targets()
    which = np.flatnonzero(data.actual.any(1))
    if n:
        which = which[:n]
    opening = np.where(data.actual[which, 0], 0, 1)
    records = {}
    now = time.perf_counter()
    for i, row in enumerate(which):
        rank = int(data.actual[row].argmax())
        doc = data.ids[row, rank]
        mass, raw = data.gather(row, rank)
        q, tokens = data.tokens(row, rank)
        count = len(tokens)

        def save(key, budget, loc, row=row, doc=doc):
            low, high, prob = loc
            hit = data.covered(row, doc, low, high)
            records.setdefault((key, budget), []).append((hit, high - low, prob))

        strategies = {
            "overlap": Windows(text_signal(q, tokens)),
            "points": Windows(mass.astype("d") / mass.sum(dtype="d")),
            "mid": Windows(positive(raw[:, 2])),
            "joint": Windows.posterior(raw),
            "hot": Windows.posterior(raw, temp=1.7),
            "soft": Windows.posterior(raw, temp=2.5),
        }
        for width in WIDTHS:
            w = min(count, width)
            center = (count - w) // 2
            save("center", str(width), (center, center + w, 0.0))
            for key, law in strategies.items():
                p = law.best(width)
                save(key, str(width), (p.start, p.end, p.covered))
                if key == "joint":
                    p = law.best(width, buffer=10, weight=1.0)
                    save("buffer", str(width), (p.start, p.end, p.covered))
        for key in ["joint", "hot", "soft", "points"]:
            for level in [0.80, 0.90, 0.95, 0.975, 0.99]:
                law = strategies[key]
                p = law.shortest(level)
                save(key, "p" + str(level), (p.start, p.end, p.covered))
        save("uncropped", "full", (0, count, 1.0))
        if (i + 1) % 2048 == 0:
            print(split, i + 1, round(time.perf_counter() - now, 1), flush=True)
    summary = []
    paired = []
    for (key, budget), result in records.items():
        values = np.asarray(result, "d")
        for group, idx in [
            ("all", np.ones(len(which), bool)),
            ("first", opening == 0),
            ("later", opening == 1),
        ]:
            if not idx.any():
                continue
            actual, words, confidence = values[idx].T
            mean, med, high = timings(words)
            summary.append(
                dict(
                    group=group,
                    method=key,
                    budget=budget,
                    n=len(actual),
                    eligible=len(which),
                    requests=data.N,
                    covered=actual.mean(),
                    tokens=mean,
                    median=med,
                    p95=high,
                    forecast=confidence.mean(),
                    bias=(confidence - actual).mean(),
                )
            )
        if key in ("joint", "buffer", "points") and budget.isnumeric():
            for control in ["center", "overlap", "points", "joint"]:
                prev = np.asarray(records[(control, budget)], "d")
                d, lo, hi = bootstrap(values[:, 0] - prev[:, 0], data.group[which])
                paired.append(
                    dict(method=key, control=control, width=budget, delta=d, lo=lo, hi=hi)
                )
    root = f"aperture_{split}_{tag}" + (f"_n{n}" if n else "")
    write(root, summary)
    write(root + "_diff", paired)
    recall = []
    for weight in [0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]:
        for mode, extra in [
            ("raw", data.evidence),
            ("bounded", np.log(expit(data.evidence.astype("d")).clip(min=1.0e-15))),
        ]:
            z = data.prior + weight * extra
            order = np.argsort(-z, 1, kind="stable")
            hits = np.take_along_axis(data.actual, order, axis=1)
            d, lwr, u = bootstrap(hits[:, 0].astype(int) - data.actual[:, 0], data.group)
            recall.append(
                dict(
                    method=mode,
                    weight=weight,
                    hit=hits[:, 0].mean(),
                    pair=hits[:, :2].any(1).mean(),
                    fourth=hits[:, :4].any(1).mean(),
                    eligible=data.actual.any(1).mean(),
                    delta=d,
                    lo=lwr,
                    hi=u,
                    changes=np.mean(order[:, 0] != 0),
                )
            )
    write(root + "_rank", recall)
    np.savez_compressed(
        RESULTS / (root + "_rows.npz"),
        ids=which,
        **{k + "_" + s: np.array(v, "f") for (k, s), v in records.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--n", type=int, default=0)
    p.add_argument("splits", nargs="+")
    a = p.parse_args()
    for name in a.splits:
        screen(name, a.tag, a.n)
