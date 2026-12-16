"""Features available before the first answer and on buying one further answer."""

import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .cube_solve import ADD, ARC

STOP = frozenset(
    """a an the and or as in on at for to of into by with from about after before
    he her hers him his it its she they them these their this those that there
    is am are were was been be being had have has do did does so but if would can
    why who which where how what whose when whom i my your you""".split()
)
NUM = tuple(range(16))
IDX = tuple(range(4))
BITS = np.array([[(s >> i) & 1 for i in IDX] for s in NUM])
INDICES = [tuple(i for i in IDX if (s >> i) & 1) for s in NUM]
PAIR = tuple(combinations(IDX, 2))
PAIR_MAP = [tuple(j for j, (i, k) in enumerate(PAIR) if BITS[s, i] and BITS[s, k]) for s in NUM]
ONE = [tuple(j for j, pair in enumerate(PAIR) if i in pair) for i in IDX]


@dataclass(frozen=True)
class Message:
    """A single visible answer. No address, reference, grade or later response."""

    text: str
    generated: int
    abstained: bool

    def __post_init__(self):
        if (
            not isinstance(self.text, str)
            or not 1 <= self.generated <= 80
            or not isinstance(self.abstained, bool)
        ):
            raise ValueError("Check first answer")


class Words:
    def __init__(self, text):
        raw = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text)
        self.tokens = [x.lower() for x in raw]
        self.words = set(self.tokens) - STOP
        self.names = {x.lower() for x in raw if x.istitle()} - STOP
        self.pairs = set(zip(self.tokens[:-1], self.tokens[1:], strict=True))
        self.shape = (
            len(text),
            len(raw),
            len(self.words),
            len(self.names),
            sum(x.isdigit() for x in raw),
            len(self.words) / max(1, len(raw)),
            sum(text.count(k) for k in ".,!?;"),
        )

    def overlap(self, other):
        w = len(self.words & other.words)
        return (
            w,
            w / max(1, len(self.words)),
            w / max(1, len(other.words)),
            len(self.names & other.names),
            len(self.pairs & other.pairs),
            sum(x in self.words for x in other.tokens),
        )


def probability(p):
    z = np.asarray(p, dtype=float)
    if z.shape != (4,) or not np.all((z >= 0) & (z <= 1)):
        raise ValueError("Check exposure")
    return z


def distribution(p):
    z = probability(p)
    return np.prod(np.where(BITS, z, 1 - z), axis=1)


class Screen:
    """Overlap, shape, token bill and gap information from four supplied texts."""

    def __init__(self, question, docs, positions, price):
        bill = np.asarray(price)
        if (
            len(docs) != 4
            or len(positions) != 4
            or tuple(sorted(set(positions))) != tuple(positions)
            or bill.shape != (16,)
            or bill.dtype.kind not in "iu"
            or bill.min() < 1
        ):
            raise ValueError("Check passages, order and prices")
        self.price = bill.copy()
        q = self.q = Words(question)
        self.docs = [Words(doc) for doc in docs]
        self.intersections = [q.words & doc.words for doc in self.docs]
        self.hits = [len(z) for z in self.intersections]
        self.covered = [set().union(*(self.intersections[i] for i in ids)) for ids in INDICES]
        self.both = [set().union(*(self.docs[i].words for i in ids)) for ids in INDICES]
        self.gaps = [positions[j] - positions[i] for i, j in PAIR]
        self.shared = [len(self.docs[j].words & self.docs[i].words) for i, j in PAIR]
        self.common = [len(self.intersections[j] & self.intersections[i]) for i, j in PAIR]
        self.single = [
            (*d.shape, *q.overlap(d), bill[1 << i] - bill[0], min(self.gaps[j] for j in ONE[i]))
            for i, d in enumerate(self.docs)
        ]
        self.pool = np.array([self._group(s) for s in NUM], dtype=np.float64)
        self.input = [
            *q.shape,
            *(int(k in q.tokens) for k in ("who", "where", "when", "how", "what", "why", "and")),
            *self.gaps,
            *self.shared,
            *self.common,
            *np.asarray(self.single).ravel(),
            *bill,
        ]
        self.v = np.array([[*self.input, *BITS[s], *self.pool[s], *self.pool[15 ^ s]] for s in NUM])

    def _group(self, s):
        ids = INDICES[s]
        pair = PAIR_MAP[s]
        own = [self.hits[i] for i in ids]
        gaps = [self.gaps[j] for j in pair]
        cover = len(self.covered[s])
        total = sum(own)
        return [
            len(ids),
            self.price[s],
            self.price[s] / self.price[-1],
            min(own, default=0),
            max(own, default=0),
            total,
            cover,
            cover / max(1, len(self.q.words)),
            len(self.covered[s] - self.covered[15 ^ s]),
            len(self.both[s]),
            total - cover,
            len(self.both[s] & self.both[15 ^ s]),
            max(gaps, default=0),
            min(gaps, default=0),
            sum(self.shared[j] for j in pair),
            sum(self.common[j] for j in pair),
        ]

    def component(self, p, i):
        if i not in IDX:
            raise ValueError("Check derivative")
        z = probability(p).copy()
        z[i] = 0.0
        w = distribution(z)
        zplus = z.copy()
        zplus[i] = 1.0
        a = w @ self.pool
        b = distribution(zplus) @ self.pool
        interaction = [
            (z[pair[0] + pair[1] - i], self.gaps[j], self.shared[j], self.common[j])
            for j, pair in enumerate(PAIR)
            if i in pair
        ]
        conditional = [sum(r[0] * r[k] for r in interaction) for k in (1, 2, 3)]
        return [
            *self.input,
            *z,
            *BITS[1 << i],
            *self.single[i],
            *conditional,
            *a,
            *b,
            *(b - a),
            *(w @ self.pool[::-1]),
        ]

    def edges(self):
        return np.array([self.component(BITS[s], (s ^ t).bit_length() - 1) for s, t in ARC])

    def probes(self, points):
        return np.array([self.component(p, i) for p in points for i in IDX])

    def follow(self, s, t, response):
        if (s, t) not in ADD or type(response) is not Message:
            raise ValueError("Need a paid first response and a strict superset")
        u = Words(response.text)
        more = t ^ s
        return [
            *self.v[s],
            *BITS[t],
            *self.pool[t],
            *self.pool[more],
            *(self.pool[t] - self.pool[s]),
            int(response.abstained),
            response.generated,
            int(response.generated == 80),
            int(response.text.strip().endswith((".", "!", "?"))),
            *u.shape,
            *u.overlap(self.q),
            *(f for d in self.docs for f in u.overlap(d)),
            *(len(u.words & self.both[j]) for j in (s, more, t, 15 ^ t)),
            len(u.words - self.both[s]),
            len(u.words - self.both[t]),
            len((u.words - self.both[s]) & self.both[more]),
        ]

    def heuristic(self):
        """One choice of each size. No known answers or predicted utilities."""
        result = {}
        chosen = 0
        for k in range(1, 5):
            menu = [s for s in NUM if len(INDICES[s]) == k]

            def choose(key, candidates=menu):
                return min(
                    candidates, key=lambda option: (-key(option), int(self.price[option]), option)
                )

            chosen = choose(
                lambda s: len(self.covered[s]),
                [s for s in menu if s & chosen == chosen],
            )
            result[f"first{k}"] = (1 << k) - 1
            result[f"last{k}"] = 16 - (1 << (4 - k))
            result[f"shortest{k}"] = choose(lambda s: -int(self.price[s]))
            result[f"longest{k}"] = choose(lambda s: int(self.price[s]))
            result[f"single{k}"] = choose(lambda s: sum(self.hits[i] for i in INDICES[s]))
            result[f"joint{k}"] = choose(lambda s: len(self.covered[s]))
            result[f"greedy{k}"] = chosen
        return result


def legal_follow(screen, source, answer):
    """The interface admits one visible answer only, never the whole grade table."""
    labels = [t for s, t in ADD if s == source]
    if source not in range(1, 16):
        raise ValueError("First decision must be nonempty")
    return labels, [screen.follow(source, t, answer) for t in labels]
