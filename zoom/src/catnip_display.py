"""Nested and independent decisions made using a single supplied passage."""

from dataclasses import dataclass

import numpy as np

from .azalea_scope import Guard
from .bluebell import LEVELS, WORD, View, paths
from .catnip import catalog, incidence
from .catnip_features import FEATURES
from .catnip_fit import SCHEDULE, key
from .guten import check

MIX = ("duo", "cue_overlap", "risk_overlap", "risk_cue", "risk_place", "full")
WEIGHTS = {"equal": (1, 1), "short": (3, 1), "wide": (1, 3), "free": (0, 0)}
HEADS = (*(key(*c) for c in SCHEDULE), *FEATURES, *MIX)
NAMES = ("earlier", *(s + "__" + t for s in HEADS for t in WEIGHTS))
JOINT = np.array([s.startswith("joint_") for s in NAMES])
NESTED = np.array([not s.endswith("__free") for s in NAMES])
BASE = np.array([s.split("__")[0] in (*FEATURES, *MIX) for s in NAMES])
PRIMARY = JOINT & NESTED
check(len(set(NAMES)) == len(NAMES) == 133 and PRIMARY.sum() == 12)


def signals(x, beta):
    f = dict(zip(FEATURES, x.T, strict=True))
    duo = (f["all"] + f["change"]) / 2
    overlaps = f["overlap"] + f["distinct"]
    guess = np.column_stack(
        [
            duo,
            f["cue"] + overlaps,
            duo + 0.25 * overlaps,
            duo + 0.25 * f["cue"],
            duo + 0.2 * f["early"],
            f["average"] + 0.25 * (f["cue"] + overlaps),
        ]
    )
    value = np.column_stack([x @ beta.T, x, guess])
    check(
        value.shape == (len(x), len(HEADS))
        and np.isfinite(value).all()
        and np.abs(value).max() < 1e5
    )
    return np.rint(value * 1e8).astype("i8")


def plan(lengths, value):
    q, v = catalog(lengths)
    n = len(lengths)
    score = incidence(q, n) @ value
    answers = []
    for a, b in WEIGHTS.values():
        if a + b:
            answers.append(q[np.argmax(a * score[:, 0, :] + b * score[:, 1, :], axis=0)])
        else:
            answers.append(
                np.column_stack([x[np.argmax(incidence(x, n) @ value, axis=0)] for x in v])
            )
    decisions = np.stack(answers, axis=1).reshape(-1, 2)
    return decisions, len(q), tuple(map(len, v))


def exact(item, stored, x, beta):
    views = paths(item)
    first = [sum(1 << j for j in v.sections) for v in views]
    lengths = tuple(map(len, stored.units))
    n = len(lengths)
    pair, steps, ind = plan(lengths, signals(x, beta))
    check(first[0] == 0 and first[-1] == (1 << n) - 1)
    scores = np.zeros((len(NAMES), 4), "i")
    scores[:, 3] = (1 << n) - 1
    scores[0] = first
    scores[1:, 1:3] = pair
    return scores, steps, ind


@dataclass
class Material:
    text: str
    guard: Guard
    starts: list
    ends: list

    @classmethod
    def from_item(cls, item):
        source = item.passage
        words = list(WORD.finditer(source))
        guard = Guard.make([a[0] for a in words])
        return cls(source, guard, [v.start() for v in words], [v.end() for v in words])

    def display(self, mask):
        g = self.guard
        order = tuple(i for i in range(len(g.blocked)) if mask >> i & 1)
        check(sum(1 << i for i in order) == mask)
        selected = []
        for i in order:
            left, r = map(int, g.bounds[i : i + 2])
            if selected and selected[-1][1] == left:
                selected[-1] = (selected[-1][0], r)
            else:
                selected.append((left, r))
        address = tuple(
            (self.starts[a] if a else 0, self.ends[b - 1] if b < len(self.ends) else len(self.text))
            for a, b in selected
        )
        bits = tuple(self.text[a:b] for a, b in address)
        audit = g.inspect(selected)
        check(not audit["partial"] and not audit["broken"])
        check(sum(len(t.split()) for t in bits) == audit["words"])
        return order, tuple(selected), address, bits, audit["words"], audit["markers"]

    def show(self, codes):
        return tuple(View(w, *self.display(int(k))) for w, k in zip(LEVELS, codes, strict=True))


def audit(item, codes):
    material = Material.from_item(item)
    check(codes.shape == (len(NAMES), 4) and codes.min() == 0)
    n = len(material.guard.blocked)
    lengths = np.diff(material.guard.bounds)
    check(np.all(codes[:, 0] == 0) and np.all(codes[:, 3] == (1 << n) - 1))
    seen = incidence(codes, n)
    spend = seen @ lengths
    check((spend <= LEVELS).all())
    losses = (np.maximum(0, -np.diff(seen, axis=1)) @ lengths).sum(-1)
    check((losses[NESTED] == 0).all())
    unique = np.unique(codes)
    source = item.passage.split()
    utf8 = item.passage.encode()
    for k in unique:
        order, runs, addr, bits, count, cues = material.display(int(k))
        wanted = tuple(
            w
            for j in order
            for w in source[material.guard.bounds[j] : material.guard.bounds[j + 1]]
        )
        check(wanted == tuple(w for sent in bits for w in sent.split()))
        check(count == sum(lengths[list(order)]))
        for (a, b), text in zip(addr, bits, strict=True):
            check(
                utf8[len(item.passage[:a].encode()) : len(item.passage[:b].encode())]
                == text.encode()
            )
    check(material.show(codes[0]) == paths(item))
    return spend, losses, len(unique)
