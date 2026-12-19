"""Plan a reading path from document structure, the current extract and future use."""

import re
from collections import Counter

import numpy as np

from .data import OUT
from .increments import state_inputs
from .overview import BUDGETS, STOP, document_features, tokens


def extra_features(texts, title, f):
    """Paragraph cues are observable. Abstract, target provenance and summaries are not."""
    x = [s.lower() for s in texts]
    n = len(x)
    pos = np.arange(n)
    start = np.array(
        [
            bool(
                re.search(
                    r"\b(?:our|the|main|key|following|these|several|three|two|of|paper|work|major) contributions?\b|\bcontributions? (?:are|of|include|can|is|as)|we contribute|we summarize|our key results",
                    s,
                )
            )
            for s in x
        ]
    )
    marker = np.array(
        [bool(re.search(r"[•●▪]|(?:^|\s)\([i1234v]+\)|(?:^|\s)[1-5]\)", s)) for s in x]
    )
    nearby = np.where(start, pos, -100)
    previous = pos - np.maximum.accumulate(nearby)
    near = np.array([start[max(0, i - 5) : i + 1].sum() for i in pos])
    feats = [start, marker, previous, np.minimum(20, previous), near, marker * (previous <= 6)]
    for key in [start, marker, np.array(["we " in s for s in x]), f["title"]]:
        for shift in [-3, -2, -1, 1, 2, 3]:
            vals = np.roll(key, shift)
            if shift > 0:
                vals[:shift] = 0
            else:
                vals[shift:] = 0
            feats.append(vals)
    for pattern in [
        r"\bwe\b",
        r"\bour\b",
        r"\b(?:show|simple|propose|demonstrate|release|describe|improve|effective)\b",
        r"\b(?:novel|new|address|the first)\b",
        r"^(?:we |our |in (?:this|our) |this (?:paper|work) )",
        r"\b(?:denote|define|proof|let|cite|et al|lemma|figure|table|equation|section)\b",
        r"\b(?:framework|approach|method|technique|scheme|algorithm|strategy|procedure|architecture|theory|loss|model|results|analysis|empirical)\b",
        r"\b(?:as follows|in summary|in particular|follows|above|threefold|conclude|in conclusion)\b",
        r"[≪≥−+∗∇∈∥↓~_]",
        r"^[a-z][a-z]+[:.]",
        r"[()\[\]•]",
    ]:
        pat = re.compile(pattern)
        value = np.array([len(pat.findall(s)) for s in x])
        feats.extend([value, value / f["lens"]])

    def ngrams(t, order):
        return [tuple(t[i : i + order]) for i in range(len(t) - order + 1)]

    for k in (1, 2, 3):
        ng = [ngrams([w for w in sent if k > 1 or w not in STOP], k) for sent in f["seq"]]
        freq = Counter(g for sent in ng for g in set(sent))
        tit = set(ngrams(tokens(title), k))
        cap = set(g for sent in ng[:5] for g in sent)
        last = set(g for sent in ng[-18:] for g in sent)
        for group in [tit, cap, last, {t for t, m in freq.items() if m >= 3}]:
            a = np.array([len(group.intersection(v)) for v in ng])
            feats.extend([a, a / f["lens"]])
    return np.column_stack(feats).astype("f")


def make(texts, title):
    f = document_features(texts, title)
    f["struct"] = extra_features(texts, title, f)
    return f


def inputs(f, sel):
    return np.column_stack([state_inputs(f, sel), f["struct"]])


class Joint:
    def __init__(self):
        from catboost import CatBoostRegressor

        self.models = [
            CatBoostRegressor().load_model(str(OUT / f"joint-{j}.cbm")) for j in range(3)
        ]

    def prepare(self, texts, title):
        f = make(texts, title)
        f["joint_cache"] = {}
        f["first_joint"] = np.column_stack([self.values(f, j, []) for j in range(3)])
        return f

    def values(self, f, j, sel):
        k = (j, tuple(sorted(sel)))
        c = f["joint_cache"]
        if k not in c:
            c[k] = self.models[j].predict(inputs(f, sel), thread_count=1)
        return c[k]

    def plan(
        self,
        f,
        weight=0.25,
        gamma=0.75,
        div=0.0,
        independent=False,
        adaptive=True,
        cap=BUDGETS,
        discount=0.5,
        brief=True,
        old_mix=0.0,
    ):
        """Price the future word budget when committing an early sentence."""
        if independent and weight:
            raise ValueError("Lookahead assumes a shared path.")
        sel = []
        paths = []
        lens = f["lens"]
        values = f["first_joint"]
        base = (lens + 5) ** 0.77
        for j, budget in enumerate(cap):
            if independent:
                sel = []
            while True:
                available = lens <= budget - sum(lens[sel])
                available[sel] = False
                ids = np.flatnonzero(available)
                if not len(ids):
                    break
                u = self.values(f, j, sel) if adaptive and j else values[:, j]
                if old_mix and j > 0:
                    u = (1 - old_mix) * u + old_mix * f["pred"][:, j]
                if j == 0:
                    gain = u
                else:
                    gain = u * base / lens**gamma
                # The shadow price is the per-word value at the future budget cutoff.
                if weight and j < 2:
                    current_scale = np.quantile(abs(gain), 0.95).clip(min=0.001)
                    gain = gain / current_scale
                    for later in range(j + 1, 3):
                        later_gain = values[:, later] * base
                        cost = later_gain / lens
                        order = np.argsort(-cost)
                        ix = min(len(order) - 1, np.searchsorted(lens[order].cumsum(), cap[later]))
                        surplus = later_gain - cost[order[ix]] * lens
                        gain = gain + weight * (discount ** (later - j - 1)) * surplus / np.maximum(
                            np.quantile(abs(surplus), 0.95), 0.01
                        )
                if div and sel:
                    gain = gain - div * gain.max() * f["sim"][:, sel].max(1)
                sel.append(int(ids[gain[ids].argmax()]))
                if j == 0 and brief:
                    break
            paths.append(sorted(sel))
        return paths
