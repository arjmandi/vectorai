"""Policy improvement for exact contrasts given uncertain single-occurrence forecasts."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from random import Random

import numpy as np

from .anemone import valid
from .aster import answer, bits, unresolved

PRICES = {"calls": (1, 0), "words": (0, 1), "blend": (64, 1)}
FIXED = ("first", "short", "long", "random", "positive", "negative", "density")


def signatures(runs, spans, weights):
    """Integer masses on the observable single-interval outcome vectors."""
    valid(spans.shape == (len(weights), 2) and len(weights) > 0 and weights.dtype.kind in "iu")
    valid((weights >= 0).all() and (spans[:, 0] < spans[:, 1]).all())
    if not runs:
        return {0: sum(map(int, weights))}
    x, y = np.asarray(runs).T
    ids = (x <= spans[:, 0, None]) & (spans[:, 1, None] <= y)
    packed = np.packbits(ids, axis=1, bitorder="little")
    mass = Counter()
    for z, w in zip(packed, weights, strict=True):
        if w:
            mass[int.from_bytes(z.tobytes(), "little")] += int(w)
    valid(mass)
    return dict(mass)


def payment(counts, price):
    return counts[0] * price[0] + counts[1] * price[1]


def ordering(v, mass, seed):
    n = len(v.runs)
    seq = list(range(n))
    Random(seed).shuffle(seq)
    length = [r - lft for lft, r in v.runs]
    frequency = [sum(w for z, w in mass.items() if z >> i & 1) for i in range(n)]

    def rank(fn):
        return tuple(sorted(range(n), key=fn))

    orders = dict(
        first=tuple(range(n)),
        short=rank(lambda i: length[i]),
        long=rank(lambda i: -length[i]),
        random=tuple(seq),
        positive=rank(lambda i: -frequency[i]),
        negative=rank(lambda i: frequency[i]),
        density=rank(lambda i: -Fraction(frequency[i], length[i])),
    )
    valid(tuple(orders) == FIXED)
    return orders


@dataclass(frozen=True)
class Trace:
    delta: tuple
    probes: tuple
    words: int
    exhausted: bool
    first_unknown: int
    rest: int
    forecast: int
    base: int
    branch: int


class Reader:
    def __init__(self, v, mass, seed):
        self.v = v
        self.mass = mass
        self.total = sum(mass.values())
        valid(self.total > 0 and all(w > 0 and 0 <= z < 1 << len(v.runs) for z, w in mass.items()))
        self.orders = ordering(v, mass, seed)
        self.length = [b - a for a, b in v.runs]
        self.work = {}
        self.path = {}
        self.expected = {}

    def needed(self, state):
        if state not in self.work:
            self.work[state] = unresolved(self.v.frames, *state)
        return self.work[state]

    def move(self, state, i, value):
        yes, no = state
        changed = (yes | self.v.entails[i], no) if value else (yes, no | self.v.excludes[i])
        valid(not changed[0] & changed[1] and state != changed)
        return changed

    def execute(self, state, key, ask):
        selected = []
        seq = self.orders[key]
        while required := self.needed(state):
            i = next(i for i in seq if required >> i & 1)
            selected.append(i)
            state = self.move(state, i, ask(self.v.runs[i]))
        return answer(self.v.frames, *state), tuple(selected)

    def simulate(self, state, key, z):
        """Price the base order in a possible world. Never call the actual oracle here."""
        orig = (state, key, z)
        if orig not in self.path:
            count = words = 0
            for i in self.orders[key]:
                if not (self.needed(state) >> i & 1):
                    continue
                count += 1
                words += self.length[i]
                state = self.move(state, i, z >> i & 1)
            valid(not self.needed(state))
            self.path[orig] = (count, words)
        return self.path[orig]

    def totals(self, state):
        if state not in self.expected:
            yes, no = state
            matches = [(z, w) for z, w in self.mass.items() if z & yes == yes and not z & no]
            m = sum(w for z, w in matches)
            cost = {}
            for k in FIXED:
                a = b = 0
                for z, w in matches:
                    n, lng = self.simulate(state, k, z)
                    a += n * w
                    b += lng * w
                cost[k] = (a, b)
            self.expected[state] = (m, cost)
        return self.expected[state]

    def direct(self, state, price):
        m, orders = self.totals(state)
        value, idx = min((payment(orders[k], price), i) for i, k in enumerate(FIXED))
        return value, FIXED[idx], m

    def plan(self, state, price):
        base, _, m = self.direct(state, price)
        valid(m > 0 and self.needed(state))
        choices = []
        for i in bits(self.needed(state)):
            a, _, p = self.direct(self.move(state, i, True), price)
            b, _, q = self.direct(self.move(state, i, False), price)
            valid(p + q == m)
            value = m * payment((1, self.length[i]), price) + a + b
            choices.append((value, i))
        winner, j = min(choices)
        valid(winner <= base)
        return j, winner, base

    def run(self, tag, ask):
        price = PRICES[tag]
        state = (0, 0)
        base, _, _ = self.direct(state, price)
        first_bound = 0
        items = []
        unseen = False
        rest = 0
        first = 0
        while self.needed(state):
            m, price_list = self.totals(state)
            if not m:
                unseen = True
                first = len(items)
                delta, extra = self.execute(state, "first" if tag == "words" else "long", ask)
                rest = len(extra)
                items.extend(extra)
                break
            i, value, reference = self.plan(state, price)
            if not items:
                first_bound = value
                valid(reference == base)
            items.append(i)
            state = self.move(state, i, ask(self.v.runs[i]))
        else:
            delta = answer(self.v.frames, *state)
        valid(len(set(items)) == len(items))
        return Trace(
            delta,
            tuple(items),
            sum(self.length[i] for i in items),
            unseen,
            first,
            rest,
            first_bound,
            base,
            len(self.expected),
        )
