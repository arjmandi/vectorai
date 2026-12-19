"""Choose on validation questions. Reveal labels after computing visitor decisions."""

import json
import time

import numpy as np

from src.library_dp import allocate, rewards
from src.library_policy import render
from src.library_search import METHODS, order, take

from .common import write
from .library_route import SAVE, material
from .library_scores import Replay, gate
from .volume_data import gold, titles

CONFIG = SAVE / "study.json"
DEPTH = (8, 32)
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
OBJECTIVES = (0.0, 1 / 3, 2 / 3, 1.0)


class Truth:
    def __init__(self, part):
        docs, _, j, perm = material(part)
        self.words = np.array([len(t.split()) for r in docs for t in r])
        self.title = j
        self.id = np.array(titles(part))[j]
        self.origin = np.r_[0, np.cumsum(list(map(len, docs)))]
        need = []
        targets = []
        strict = []
        for t, k in enumerate(titles(part)):
            data = gold(k)
            for labels in data["target"]:
                need.append(len(labels))
                for seen, method in ((targets, "aligned"), (strict, "strict")):
                    seen.append([[self.origin[t] + v for v in data[method][i]] for i in labels])
        self.need = np.array(need)[perm]
        self.maps = {}
        self.groups = {}
        for name, group in [("primary", targets), ("strict", strict)]:
            eligible = np.array([all(row) for row in group])
            self.groups[name] = eligible[perm] & (self.id != 37)
            tags = [[(pos, 1 << i) for i, col in enumerate(row) for pos in col] for row in group]
            w = max(map(len, tags))
            q = np.full((len(group), w), -1, "i")
            bits = np.zeros((len(group), w), "u1")
            for r, values in enumerate(tags):
                for i, (v, z) in enumerate(values):
                    q[r, i], bits[r, i] = v, z
            self.maps[name] = (q[perm], bits[perm])
        self.groups["all"] = np.ones(len(self.need), bool)
        self.groups["unique"] = self.groups["primary"] & (self.id != 35)
        for k in range(1, 5):
            self.groups[f"hop{k}"] = self.groups["primary"] & (self.need == k)

    def evaluate(self, ids, method="primary"):
        idx, mask = self.maps[method]
        if (
            len(ids) != len(idx)
            or ids.ndim != 2
            or ids.min() < 0
            or ids.max() >= self.origin[-1]
            or ids.dtype.kind not in "iu"
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
        ):
            raise ValueError("Check search response")
        out = np.zeros_like(ids, "u1")
        for a, b in zip(idx.T, mask.T, strict=True):
            out |= np.where(ids == a[:, None], b[:, None], 0)
        return out

    def share(self, ids, method="primary"):
        return (
            np.bitwise_count(np.bitwise_or.reduce(self.evaluate(ids, method), axis=1)) / self.need
        )


def ranked(sources, prob, c):
    ids = np.stack([m[0] for m in sources.items], axis=1)
    x = np.stack([m[1] for m in sources.items], axis=1)
    n, b, m = x.shape
    seq = order(prob)
    inv = np.arange(n)[:, None]
    return ids[inv, seq], x[inv, seq], take(prob, seq), np.repeat(c, b, axis=0)


def views(ids, p, c, whole, fraction, blend, levels=DEPTH):
    a = allocate(p, c, whole, fraction, blend, levels)
    return render(ids[:, :, : max(levels)], fraction, p, a.counts, levels)


def choices():
    size, p, c = gate("val", False)
    truth = Truth("val")
    ok = truth.groups["primary"]
    rows = []
    for mode in METHODS:
        for context in (False, True):
            listing = Replay("val", mode, False, context)
            ids, x, p_sorted, dist = ranked(listing, p, c)
            n, b, w = x.shape
            for scale in SCALES:
                start = time.perf_counter()
                levels = [
                    v.reshape(n, b, max(DEPTH) + 1)
                    for v in rewards(x.reshape(-1, w), dist, scale, max(DEPTH))
                ]
                for blend in OBJECTIVES:
                    selected = views(ids, p_sorted, c, *levels, blend)
                    row = dict(mode=mode, context=context, scale=scale, blend=blend)
                    for k, v in selected.items():
                        z = truth.share(v)[ok]
                        row[f"complete{k}"] = (z == 1).mean()
                        row[f"share{k}"] = z.mean()
                    row["objective"] = np.mean(
                        [row[f"complete{k}"] + 0.5 * row[f"share{k}"] for k in DEPTH]
                    )
                    rows.append(row)
                print(mode, context, scale, round(time.perf_counter() - start, 3), flush=True)
    write("library_select", rows)
    plan = {}
    for mode in METHODS:
        for context in (False, True):
            options = [r for r in rows if r["mode"] == mode and r["context"] == context]
            winner = max(options, key=lambda r: r["objective"])
            plan[mode + ("" if context else "_flat")] = winner
    plan["primary"] = max(plan, key=lambda k: plan[k]["objective"])
    plan["cheap"] = max(
        (k for k in plan if k not in ("primary", "dense", "dense_flat")),
        key=lambda k: plan[k]["objective"],
    )
    print(plan)
    CONFIG.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    choices()
