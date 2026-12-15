"""Build a reference-free comparison graph of alternative readings of an article."""

import re
from dataclasses import dataclass

import numpy as np

from .edit_graph import Paths, indicator
from .ladder import Aim, Lens, Proposal, ladder, plan
from .overview import BUDGETS
from .scope import cues

NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|none|cannot|nobody|nothing|nowhere|without|unless)\b|n['’]t\b",
    re.I,
)


def protect(words, extended=False):
    terms = [w for group in words for w in group]
    length = np.array(list(map(len, words)), int)
    flags = cues(terms, extended=extended)
    start = 0
    for part in words:
        stop = start + len(part)
        if NEGATION.search(" ".join(part)):
            flags[start:stop] = True
        start = stop
    return Proposal.build(length, flags)


def window(goal):
    """For each sentence return its best valid single short quote and value."""
    group = goal.group
    width = max(group.length)
    i, j = np.triu_indices(width, k=goal.aim.least - 1)
    good = (j - i) < goal.cap
    i, j = i[good], j[good]
    starts = np.r_[0, (group.length + 1).cumsum()[:-1]]
    h, k = np.nonzero(group.length[:, None] > j[None, :])
    a = starts[h] + i[k]
    b = starts[h] + j[k] + 1
    # In a single run the only possible implication violations are at its ends.
    keep = ~(np.r_[False, group.scope.left][a] | np.r_[group.scope.right, False][b - 1])
    h, a, b = h[keep], a[keep], b[keep]
    if not len(h):
        return []
    sites = np.r_[0.0, np.cumsum(goal.site)]
    links = np.r_[0.0, np.cumsum(goal.edge)]
    v = (sites[b] - sites[a] + links[b - 1] - links[a] - goal.aim.fee) / (goal.aim.target + b - a)
    # First maximum in source order. The tie rule is deliberately explicit.
    best = np.full(len(starts), -np.inf)
    np.maximum.at(best, h, v)
    ix = np.flatnonzero(best[h] == v)
    where = np.r_[True, np.diff(h[ix]) > 0]
    ix = ix[where]
    ans = [(tuple(range(int(a[q]), int(b[q]))), float(v[q]), int(h[q])) for q in ix]
    return sorted(ans, key=lambda p: -p[1])


def make_lens(
    count=(1, 10, 14),
    target=(20, 112, 105),
    charge=0.05,
    mention=0.03,
    pair=0.25,
    focus=0.5,
    least=5,
):
    return Lens(
        tuple(
            Aim(h, least, d, charge, mention, pair, focus)
            for h, d in zip(count, target, strict=True)
        )
    )


@dataclass
class Alternatives:
    vertices: list
    baseline: dict
    paths: Paths
    priority: list
    masks: list
    guarded: Proposal

    def choose(self, scores, free=False):
        return self.unpack(self.paths.best(scores, free))

    def unpack(self, p):
        return tuple(v[k] for v, k in zip(self.vertices, p, strict=True))


def build(words, prognosis, local, extended=False):
    """One graph for all calibrators. Inputs are sorted by source order."""
    guarded = protect(words, extended)
    if local.shape != (len(words), 3) or not np.isfinite(local).all():
        raise ValueError("Check upstream scores")
    primary = make_lens()
    exact = make_lens((1, 8, 10), (20, 112, 90))
    narrow = make_lens((1, 6, 10), (14, 90, 90), 0.16, 0.0, 0.55, 0.0)
    broad = make_lens((1, 10, 16), (27, 150, 155), 0.04, 0.09, 0.15, 0.25)
    plain = make_lens((1, 6, 10), (18, 100, 125), 0.1, 0.01, 0.9, 0.5, 7)
    mixed = np.mean(
        [prognosis[name] for name in ("soft", "hard", "attention", "rich", "flow")], axis=0
    )
    machine = primary.goals(guarded, mixed)
    families = {
        "base": machine,
        "plain": plain.goals(guarded, mixed),
        "narrow": narrow.goals(guarded, mixed),
        "broad": broad.goals(guarded, mixed),
        "signal": exact.goals(guarded, prognosis["attention"]),
        "local": primary.goals(guarded, prognosis["soft"]),
        "rich": primary.goals(guarded, prognosis["rich"]),
        "derivative": primary.goals(guarded, prognosis["near"]),
        "flow": primary.goals(guarded, prognosis["flow"]),
    }
    pool = [{}, {}, {}]
    saved = {}

    def add(items, name=None):
        keys = []
        for j, p in enumerate(items):
            keys.append(pool[j].setdefault(p, len(pool[j])))
        if name is not None:
            saved[name] = tuple(keys)

    for name, g in families.items():
        if name == "base":
            selected, other = plan(g)
            add(selected, name + "_plan")
            for mode in ("ascend", "center", "descend", "free"):
                add(other[mode], name + "_" + mode)
        else:
            add(ladder(g, "ascend"), name + "_ascend")
            add(ladder(g, "free"), name + "_free")
            if name in ("narrow", "signal", "broad"):
                add(ladder(g, "center"), name + "_center")
    first, mid, last = machine
    # Include the strongest per-sentence alternatives. A possible long
    # negated sentence is excluded from a short view if it cannot fit whole.
    options = window(first)
    for p, _, _ in options[:7]:
        pool[0].setdefault(p, len(pool[0]))
    origin = np.r_[0, (guarded.length + 1).cumsum()[:-1]]
    for j in np.argsort(-local[:, 0], kind="stable")[:5]:
        if first.aim.least <= guarded.length[j] <= BUDGETS[0]:
            p = tuple(range(int(origin[j]), int(origin[j] + guarded.length[j])))
            pool[0].setdefault(p, len(pool[0]))
    ranked = sorted(pool[0], key=first.value, reverse=True)
    for k, a in enumerate(ranked):
        b = mid.solve(a)
        pool[1].setdefault(b, len(pool[1]))
        if k < 5:
            extra = families["signal"][1].solve(a)
            pool[1].setdefault(extra, len(pool[1]))
    ranked = sorted(pool[1], key=mid.value, reverse=True)
    for k, b in enumerate(ranked):
        c = last.solve(b)
        pool[2].setdefault(c, len(pool[2]))
        if k < 6:
            c = families["narrow"][2].solve(b)
            pool[2].setdefault(c, len(pool[2]))
    vertices = [list(layer) for layer in pool]
    masks = [indicator(v, len(guarded.valid)) for v in vertices]
    paths = Paths.from_indicators(masks)
    priority = [np.array([g.value(p) for p in v]) for g, v in zip(machine, vertices, strict=True)]
    return Alternatives(vertices, saved, paths, priority, masks, guarded)
