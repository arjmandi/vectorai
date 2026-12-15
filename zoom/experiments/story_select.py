"""Choose book policies on validation. The same field serves all six read limits."""

import argparse
import json
import time
from itertools import product

import numpy as np
from rapidfuzz.distance import LCSseq
from scipy.sparse import diags, load_npz

from src.data import OUT
from src.story_field import Path, compile_story, credit
from src.story_signals import LEX

from .common import write
from .story_data import HOME, ids, load, targets
from .story_features import stored

LIMITS = {"book": (256, 640, 1024), "chapter": (64, 144, 256)}
BLEND = [[0.3, 0.5, 0.2], [0.6, 0.15, 0.25], [0.1, 0.15, 0.75]]
FORMULA = OUT / "story.json"


def tokenize(s):
    return tuple(LEX.findall(s.lower()))


def cover(order, caps, cost, strict):
    """Fill integer budgets. Independent versions may replace an early sentence."""
    keep = []
    path = []
    for cap in caps:
        if not strict:
            keep = []
        x = set(keep)
        left = cap - cost[keep].sum()
        for i in order:
            if left == 0:
                break
            if i not in x and cost[i] <= left:
                keep.append(i)
                left -= cost[i]
        path.append(sorted(keep))
    return path


def slot_order(words):
    """Time-uniform nested placement using the base-2 radical inverse."""
    n = len(words)
    power = 1
    order = []
    seen = set()
    center = np.cumsum(words) - words * 0.5
    while power <= 8 * int(words.sum()):
        pos = np.arange(1, power + 1, 2) / power * words.sum() if power > 1 else np.array([0.0])
        j = np.searchsorted(center, pos).clip(0, n - 1)
        left = (j - 1).clip(0)
        choice = np.where(abs(center[left] - pos) <= abs(center[j] - pos), left, j)
        for k in choice:
            if k not in seen:
                order.append(k)
                seen.add(k)
        if len(seen) == n:
            break
        power *= 2
    return np.array([*order, *(i for i in range(n) if i not in seen)])


def greedy_mmr(bias, cost, norm, maximum, penalty):
    """Greedy diversity with incremental cosine overlap, subject to the budget."""
    n = len(bias)
    if n == 0:
        return []
    selected = []
    current = np.zeros(n)
    seen = np.zeros(n, bool)
    remain = maximum
    while remain > 0:
        ok = (~seen) & (cost <= remain)
        if not ok.any():
            break
        idx = int(np.argmax(np.where(ok, bias - penalty * current, -np.inf)))
        selected.append(idx)
        seen[idx] = True
        remain -= cost[idx]
        v = norm.getrow(idx)
        if v.nnz:
            related = norm[:, v.indices] @ v.data
            current = np.maximum(current, related)
    return sorted(selected)


class Story:
    def __init__(self, split, bid, labels=True):
        self.split, self.bid = split, bid
        self.ed = ed = load(split, bid)
        self.n = len(ed)
        self.cost = ed.costs
        self.ranges = [(0, self.n), *((a, b) for a, b, yes in ed.ranges if yes)]
        self.units = ed.units()
        self.tokens = [tokenize(s) for s in self.units]
        self.path = HOME / f"{split}-{bid}-matrix.npz"
        self.norm = None
        with np.load(stored(split, bid)) as a, np.load(HOME / f"{split}-{bid}-forecast.npz") as y:
            assert np.array_equal(a["cost"], self.cost)
            self.link = a["adj"]
            self.central = a["central"]
            self.pred = {k: y[k] for k in y}
        if labels:
            refs = targets(split, bid)
            self.refs = [[tokenize(r) for r in z] for z in [refs["book"], *refs["chapters"]]]
            assert len(self.ranges) == len(self.refs)

    def mix(self, cfg):
        return credit(self.pred[cfg["arm"]], topic=cfg["topic"], weight=BLEND[cfg["blend"]])

    def field(self, cfg):
        return compile_story(
            self.cost,
            self.ed.section,
            self.link,
            self.mix(cfg),
            **{k: cfg[k] for k in ("breadth", "spread", "cohere", "tau", "size", "penalty")},
        )

    def paths(self, cfg, how="field", mmr=None, audit=False):
        salience = self.mix(cfg)
        unary = np.maximum(0.00001, salience - cfg["penalty"] / self.cost)
        if how.startswith("field"):
            solution = self.field(cfg)
            rate = solution.rate
        elif how == "mmr":
            if self.norm is None:
                w = load_npz(self.path)
                self.norm = (
                    diags(1.0 / np.sqrt(w.multiply(w).sum(1).A.ravel().clip(min=1.0))) @ w
                ).tocsr()
        base = []
        for j, (a, b) in enumerate(self.ranges):
            axis = "chapter" if j else "book"
            caps = LIMITS[axis]
            if how == "field":
                branch = solution.path(a, b)
                if audit and j:
                    direct = Path.from_rate(self.cost, solution.tiers[-2], a, b)
                    assert np.array_equal(direct.order, branch.order)
                v = [sorted(branch.cut(q)[1].tolist()) for q in caps]
            elif how == "mmr":
                sub = self.norm[a:b]
                v = [
                    [i + a for i in greedy_mmr(unary[a:b], self.cost[a:b], sub, q, mmr)]
                    for q in caps
                ]
            else:
                if how == "lead":
                    order = np.arange(a, b)
                elif how == "timeline":
                    order = a + slot_order(self.cost[a:b])
                elif how == "central":
                    order = a + np.argsort(-self.central[a:b], kind="stable")
                elif how == "special":
                    own = credit(
                        self.pred[cfg["arm"]][a:b], topic=float(j > 0), weight=BLEND[cfg["blend"]]
                    )
                    order = a + np.argsort(-own + cfg["penalty"] / self.cost[a:b], kind="stable")
                elif how.startswith("field"):
                    order = a + np.argsort(-rate[a:b], kind="stable")
                elif how in ("free", "direct"):
                    order = a + np.argsort(-unary[a:b], kind="stable")
                else:
                    raise ValueError(how)
                v = cover(order, caps, self.cost, how not in ("free", "special", "field_free"))
            base.append(v)
        return base

    def matches(self, idx, selected):
        hyp = tuple(t for i in selected for t in self.tokens[i])
        refs = self.refs[idx]
        return sum(2 * LCSseq.similarity(hyp, z) / max(1, len(hyp) + len(z)) for z in refs) / len(
            refs
        )


def grid():
    for arm, topic, blend, fee in product(["local", "flow"], [0.0, 0.5, 1.0], range(3), [0.0, 3.0]):
        yield dict(
            arm=arm,
            topic=topic,
            blend=blend,
            penalty=fee,
            cohere=0.0,
            breadth=0.0,
            spread=0.0,
            size=384,
            tau=56.0,
        )


def options(pass_id, first=None):
    if pass_id == "base":
        for cfg in grid():
            for how in ["direct", "free", "field", "special"]:
                if how == "special" and cfg["topic"] != 0.0:
                    continue
                yield dict(cfg=cfg, how=how)
        return
    if pass_id == "mix":
        for arm in ["flow", "local"]:
            cfg = first[f"{arm}_field"]["cfg"]
            for cohere, breadth, spread, scale in product(
                [0.0, 0.15, 0.45], [0.0, 0.4, 1.5], [0.0, 0.4, 1.5], [32.0, 88.0]
            ):
                if breadth == 0.0 and spread == 0.0 and scale == 88.0:
                    continue
                yield dict(
                    cfg={
                        **cfg,
                        "cohere": cohere,
                        "breadth": breadth,
                        "spread": spread,
                        "tau": scale,
                    },
                    how="field",
                )
        for mmr in [0.25, 0.75, 1.5, 4.0]:
            yield dict(cfg=first["free"]["cfg"], how="mmr", mmr=mmr)
        return
    raise ValueError(pass_id)


def assess(pass_id, initial):
    configs = list(options(pass_id, initial))
    data = np.full((len(ids("val")), len(configs), 2, 3), np.nan)
    start = time.perf_counter()
    for i, bid in enumerate(ids("val")):
        d = Story("val", bid)
        cache = {}
        for j, opt in enumerate(configs):
            paths = d.paths(**opt)
            values = []
            for pos, sequence in enumerate(paths):
                row = []
                for taken in sequence:
                    key = pos, tuple(taken)
                    if key not in cache:
                        cache[key] = d.matches(pos, taken)
                    row.append(cache[key])
                values.append(row)
            data[i, j, 0] = values[0]
            if len(values) > 1:
                data[i, j, 1] = np.mean(values[1:], 0)
        print(
            pass_id,
            i,
            bid,
            len(configs),
            len(cache),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    stats = np.nanmean(data, 0)
    score = stats.mean((1, 2))
    names = ["book_0", "book_1", "book_2", "chapter_0", "chapter_1", "chapter_2"]
    write(
        "story_grid_" + pass_id,
        [
            dict(
                **z["cfg"],
                how=z["how"],
                mmr=z.get("mmr", 0.0),
                score=s,
                **dict(zip(names, v.ravel(), strict=True)),
            )
            for z, s, v in zip(configs, score, stats, strict=True)
        ],
    )

    def best(how, arm=None, kind=None):
        target = [
            i
            for i, z in enumerate(configs)
            if z["how"] == how
            and (not arm or z["cfg"]["arm"] == arm)
            and (kind is None or kind(z["cfg"]))
        ]
        return configs[max(target, key=lambda j: score[j])]

    if pass_id == "base":
        return {
            **{k: best(k) for k in ["direct", "free", "special"]},
            **{f"{arm}_field": best("field", arm) for arm in ("flow", "local")},
        }
    winner = best("field")
    return dict(
        order=winner,
        flow=best("field", "flow"),
        local=best("field", "local"),
        combined=best("field", kind=lambda z: z["cohere"] > 0 and z["breadth"] + z["spread"] > 0),
        no_link=best("field", kind=lambda z: z["cohere"] == 0),
        no_bonus=best("field", kind=lambda z: z["breadth"] + z["spread"] == 0),
        mmr=best("mmr"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="+", choices=["base", "mix"])
    args = p.parse_args()
    base = OUT / "story_base.json"
    for job in args.steps:
        init = {} if job == "base" else json.loads(base.read_bytes())
        cfg = {**init, **assess(job, init)}
        (base if job == "base" else FORMULA).write_text(
            json.dumps(cfg, indent=2, sort_keys=True) + "\n"
        )
        print(cfg, flush=True)
