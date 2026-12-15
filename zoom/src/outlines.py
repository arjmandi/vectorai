"""Generate article views around introductions, list structure and conclusions."""

import re
from collections import Counter

import numpy as np
from catboost import CatBoostRegressor

from .data import OUT
from .overview import STOP, tokens
from .paragraphs import ENUM, START
from .views import Potential, connect, fill, order, summarize

SPEAKER = re.compile(r"\b(?:we|our|this (?:paper|work|study))\b", re.I)
CONTRIBUTION = re.compile(
    r"\b(?:contribut(?:ions?|es?)|main findings|as follows|in summary|threefold|key results)\b",
    re.I,
)
EVIDENCE = re.compile(
    r"\b(?:outperform\w*|achiev\w*|results?|experiments?|experiments? show|empirically|improves?|significant\w*|baselines?|state.of.the.art|demonstrate|competitive|evaluation|tested|experiments? on)\b",
    re.I,
)
PRIOR = re.compile(
    r"\b(?:limitations?|previous|recent|existing|prior|challeng\w*|difficult\w*|traditional|conventional|obstacles?|suffer\w*)\b",
    re.I,
)
INTRODUCE = re.compile(
    r"\b(?:propose|introduce|study|present|solve|develop|construct|investigate|establish|analyze|improve|prove|revisit|derive|explore|address|provide|identify|report)\b",
    re.I,
)
DISCOURSE = re.compile(
    r"^(?:specifically|moreover|however|first|second|third|finally|in particular|furthermore|additionally|in addition|consequently|as a result|for example|in contrast)\b",
    re.I,
)
REFER = re.compile(
    r"\b(?:see|table|figure|fig|section|appendix|lemma|proof|theorem|algorithm [1-9]|et al|eq\.|the following|above)\b",
    re.I,
)
CAPS = re.compile(r"\b[A-Z][A-Z][A-Za-z0-9]{0,20}\b")


def layout(texts, title, f):
    n = len(texts)
    index = np.arange(n)
    colon = np.array([CONTRIBUTION.search(s) is not None for s in texts])
    item = np.array([START.match(t) is not None for t in texts])
    count = np.array([len(ENUM.findall(t)) for t in texts])
    marker = (count > 0) | item
    prev = index - np.maximum.accumulate(np.where(marker, index, -100))
    nxt = np.minimum.accumulate(np.where(marker, index, n + 100)[::-1])[::-1] - index
    distance = index - np.maximum.accumulate(np.where(colon, index, -100))
    cues = [item, count, colon, prev.clip(max=8), nxt.clip(max=8), distance.clip(max=14)]
    for s in [marker, colon]:
        for radius in [3, 7]:
            left = np.r_[0, np.cumsum(s)]
            cues.append(left[(index + 1 + radius).clip(max=n)] - left[(index - radius).clip(min=0)])
    for pattern in [SPEAKER, EVIDENCE, PRIOR, INTRODUCE, DISCOURSE, REFER, CAPS]:
        vals = np.array([len(pattern.findall(t)) for t in texts])
        cues.append(vals)
    # Reuse of rare title phrases or equations near the opening and closing paragraphs.
    words = [t for t in tokens(title) if t not in STOP]
    capnames = Counter(m for s in texts for m in set(CAPS.findall(s)))
    cues.append([sum(capnames[m] for m in set(CAPS.findall(t))) for t in texts])
    cues.append([sum(1 for w in set(seq) & set(words) if len(w) > 3) for seq in f["seq"]])
    signals = np.column_stack(cues).astype("f")
    f["layout"] = signals
    f["signals"] = np.column_stack([f["signals"], signals])
    # Locate a promising run. It is not necessarily a contribution list.
    pool = np.flatnonzero((marker | colon) & (index <= max(n * 0.4, 48)))
    if not len(pool):
        return None
    gain = 1.5 * marker + 0.9 * colon + 0.12 * signals[:, 10] + 0.22 * signals[:, 13]
    runs = np.r_[0.0, np.cumsum(gain)]
    benefit = (
        runs[(pool + 7).clip(max=n)]
        - runs[pool]
        + 0.8 * colon[pool]
        + 0.50 * marker[pool]
        - pool / n
    )
    peak = int(pool[benefit.argmax()])
    valid = pool[(pool >= peak) & (pool <= peak + 10)]
    end = int(valid[-1]) + 1
    f["layout_run"] = peak, end
    return peak, end


def broaden(g, f, run):
    if run is None:
        return g
    n = len(f["lens"])
    lens = f["lens"]
    val = f["first_joint"]
    first = list(g.vertices[0])
    mid = list(g.vertices[1])
    last = list(g.vertices[2])
    lo, hi = run
    span = np.arange(lo, min(n, hi + 1))
    content = f["layout"][span]
    priority = span[order(2.0 * content[:, 0] + 0.4 * content[:, 1] + val[span, 1])]
    brief = span[order(val[span, 0])]
    for i in [*brief[:2], *priority[:2]]:
        if lens[i] <= 48 and (i,) not in first:
            first.append((int(i),))
    title = order(val[:, 2] * (lens + 5.0) ** 0.77 / lens**0.7)
    enroll = order(val[:, 1] * (lens + 5.0) ** 0.77 / lens**0.78)
    near = np.r_[span, np.arange(hi + 1, min(n, hi + 3)), np.arange(max(lo - 2, 0), lo)]
    other = np.r_[priority, near]
    # Add a whole block, a focused list and an option to spend remaining words elsewhere.
    choices = [near, other, np.r_[other, enroll]]
    middle = set(mid)
    for a in [(), *first]:
        for seq in choices:
            second = fill(lens, a, seq, 112)
            if second and second not in middle:
                mid.append(second)
                middle.add(second)
    # Every newly introduced state, including a new opening, must have an extension.
    for s in mid[len(g.vertices[1]) :]:
        for cap in [166, 201, 224]:
            last.append(fill(lens, s, title, cap))
    return connect([first, mid, last])


def quality_features(f, states, level):
    x = summarize(f, states, level)
    lens = f["lens"]
    n = len(lens)
    lo, hi = f.get("layout_run", (-2, -2))
    loc = np.arange(n)
    run = (loc >= lo) & (loc < hi)
    mask = np.zeros((len(states), n), dtype=np.float32)
    for j, s in enumerate(states):
        mask[j, list(s)] = 1.0
    role = f["layout"]
    flags = np.column_stack(
        [
            run,
            run & (role[:, 0] > 0),
            loc < 5,
            loc < 20,
            loc > n - 12,
            loc > n - 30,
            loc == lo,
            loc == hi - 1,
            loc == lo - 1,
            loc == hi,
        ]
    )
    role_scores = mask @ (role[:, 10:17] > 0).astype("f")
    totals = mask @ flags.astype("f")
    words = mask @ (flags * lens[:, None]).astype("f")
    length = mask @ lens.astype("f")
    # Prefer excerpts in rhetorical order. These features depend only on source text.
    a = mask * (role[None, :, 12] > 0)
    b = mask * (role[None, :, 13] > 0)
    c = mask * (role[None, :, 11] > 0)
    flows = np.column_stack(
        [
            (a.cumsum(1) * b).sum(1),
            (b.cumsum(1) * c).sum(1),
            (c.cumsum(1) * b).sum(1),
            (a.cumsum(1) * b * c).sum(1),
        ]
    )
    return np.column_stack(
        [
            x,
            totals,
            words,
            words / (length[:, None] + 1.0),
            role_scores,
            flows,
            totals[:, :2] / np.maximum(1, flags[:, :2].sum(0)),
            length * int(hi > lo),
        ]
    ).astype("f")


class Outline:
    def __init__(self, ready=True):
        self.base = Potential()
        if ready:
            self.head = [
                CatBoostRegressor().load_model(str(OUT / f"outline-{k}.cbm")) for k in range(3)
            ]

    def compile(self, sentences, title):
        graph, f = self.base.compile(sentences, title)
        f["pre_layout"] = f["signals"]
        run = layout(sentences, title, f)
        return broaden(graph, f, run), f, graph

    def estimate(self, g, f):
        return [
            model.predict(quality_features(f, states, j), thread_count=1)
            for j, (states, model) in enumerate(zip(g.vertices, self.head, strict=True))
        ]

    def original(self, g, f):
        before = dict(f, signals=f["pre_layout"])
        return self.base.estimate(g, before)
