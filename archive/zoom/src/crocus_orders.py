"""Solve the six-screen instrument exactly for any assignment of forecast weights."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from random import Random

import numpy as np

from .anemone import inside, valid
from .anemone_many import visible
from .aster import bits, flag
from .crocus import CAP, UNITS, Evidence, actual, maxima, price, words

ORDERS = tuple(permutations(range(6)))
ORD_ID = {p: i for i, p in enumerate(ORDERS)}
CELLS = np.array(
    [[sum(1 << j for j in order[:i]) * 6 + k for i, k in enumerate(order)] for order in ORDERS]
)
MASK = tuple(sum(1 << z for z in range(64) if z >> i & 1) for i in range(6))
SIMPLE = (
    "first",
    "short",
    "long",
    "random",
    "positive",
    "negative",
    "density",
    "short_first",
    "mid_first",
    "long_first",
)
DECISIONS = ("ordered", "adaptive", "uniform")
NAMES = (*SIMPLE, *(m + "_" + k for m in DECISIONS for k in UNITS))


def signature(frames, truth):
    return flag(i for i, f in enumerate(frames) if actual(truth, f))


def forecast(frames, spans, weights):
    result = {}
    for (a, b), m in zip(spans, weights, strict=True):
        if m:
            z = signature(frames, ((int(a), int(b)),))
            result[z] = result.get(z, 0) + int(m)
    valid(result and min(result.values()) > 0)
    return result


def target(x):
    return tuple(((x >> j) & 1) - ((x >> (j + 3)) & 1) for j in range(3))


OUTCOMES = tuple(target(z) for z in range(64))
EQUAL = tuple(sum(1 << j for j, d in enumerate(OUTCOMES) if d == v) for v in OUTCOMES)


@dataclass(frozen=True)
class Visit:
    delta: tuple
    count: int
    words: int
    pieces: int
    repeated: int
    peak: int

    @property
    def prices(self):
        return price(self.count, self.words)


class Six:
    def __init__(self, frames, mass):
        valid(len(frames) == 6 and all(f == maxima(f) and words(f) <= CAP for f in frames))
        self.frames = frames
        self.worlds = tuple(sorted(visible((), lambda r: True, frames)))
        self.initial = flag(self.worlds)
        valid(set(mass) <= set(self.worlds) and min(mass.values()) > 0)
        self.mass = mass
        self.total = sum(mass.values())
        self.parents = {
            r: flag(j for j, f in enumerate(frames) if any(inside(r, v) for v in f))
            for p in frames
            for r in p
        }
        self.states = {}
        self.prefix = {}
        self.tree = {}

    def static(self, seed):
        p = list(range(6))
        Random(seed).shuffle(p)
        w = list(map(words, self.frames))
        v = [sum(m for x, m in self.mass.items() if x >> j & 1) for j in range(6)]

        def rank(f):
            return tuple(sorted(range(6), key=f))

        return dict(
            first=ORDERS[0],
            short=rank(lambda i: w[i]),
            long=rank(lambda i: -w[i]),
            random=tuple(p),
            positive=rank(lambda i: -v[i]),
            negative=rank(lambda i: v[i]),
            density=rank(lambda i: -Fraction(v[i], max(1, w[i]))),
            short_first=(0, 3, 1, 4, 2, 5),
            mid_first=(1, 4, 0, 3, 2, 5),
            long_first=(2, 5, 1, 4, 0, 3),
        )

    def status(self, live):
        if live not in self.states:
            valid(live and not live & ~self.initial)
            sample = (live & -live).bit_length() - 1
            q = {}
            if live & ~EQUAL[sample]:
                neg = flag(j for j in range(6) if not live & MASK[j])
                for j, mask in enumerate(MASK):
                    yes = live & mask
                    if yes and yes != live:
                        front = tuple(r for r in self.frames[j] if not self.parents[r] & neg)
                        size = words(front)
                        valid(0 < size <= CAP)
                        q[j] = (yes, live ^ yes, front, price(1, size))
                valid(q)
            self.states[live] = (q, sum(self.mass.get(z, 0) for z in bits(live)))
        return self.states[live]

    def subsets(self):
        """Compatible-world classes at every order-independent source subset."""
        if self.prefix:
            return self.prefix
        sets = [(self.initial,)]
        for old in range(1, 64):
            step = old & -old
            previous = sets[old ^ step]
            tests = MASK[step.bit_length() - 1]
            sets.append(tuple(v for live in previous for v in (live & tests, live & ~tests) if v))
        # Price every informative next bit. A finished branch incurs no further charge.
        for known, states in enumerate(sets[:-1]):
            costs = {j: [0, 0, 0, 0] for j in bits(63 ^ known)}
            for s in states:
                q, p = self.status(s)
                count = s.bit_count()
                for j, (_, _, _, unit) in q.items():
                    col = costs[j]
                    col[0] += p
                    col[1] += p * unit[1]
                    col[2] += count
                    col[3] += count * unit[1]
            self.prefix[known] = costs
        return self.prefix

    def before(self):
        g = self.subsets()
        plans = {}
        for h, k in enumerate(UNITS):
            best = {63: (0, 0, ())}
            for state in range(62, -1, -1):

                def choices(state=state, h=h, best=best):
                    for j, (a, b, c, d) in g[state].items():
                        p, q, tail = best[state | (1 << j)]
                        yield (price(a, b)[h] + p, price(c, d)[h] + q, (j, *tail))

                best[state] = min(choices())
            plans["ordered_" + k] = best[0]
        return plans

    def optimal(self, uniform=False, live=None):
        """Three prices optimized separately, with integer arithmetic and deterministic ties."""
        if live is None:
            live = self.initial
        key = (live, uniform)
        if key in self.tree:
            return self.tree[key]
        options, mass = self.status(live)
        count = live.bit_count()
        weight = count if uniform else mass
        if not options:
            out = ((0, 0, -1),) * 3
        else:
            candidates = [[] for _ in UNITS]
            for j, (p, n, _, unit) in options.items():
                a = self.optimal(uniform, p)
                b = self.optimal(uniform, n)
                for k, r in enumerate(unit):
                    candidates[k].append(
                        (r * weight + a[k][0] + b[k][0], r * count + a[k][1] + b[k][1], j)
                    )
            out = tuple(min(t) for t in candidates)
        self.tree[key] = out
        return out

    def plans(self):
        before = self.before()
        for uniform in (False, True):
            for i, (pay, sec, j) in enumerate(self.optimal(uniform)):
                name = ("uniform_" if uniform else "adaptive_") + UNITS[i]
                if not uniform:
                    valid((pay, sec) <= before["ordered_" + UNITS[i]][:2])
                before[name] = (pay, sec, j)
        return before

    def run(self, name, ask, order=None):
        live = self.initial
        count = segments = total = peak = listed = 0
        state = Evidence()
        while True:
            available, _ = self.status(live)
            if not available:
                break
            if order is not None:
                j = next(j for j in order if j in available)
            else:
                mode, unit = name.split("_")
                valid(mode in ("adaptive", "uniform"))
                _, _, j = self.optimal(mode == "uniform", live)[UNITS.index(unit)]
            yes, no, query, rates = available[j]
            charge = rates[1]
            answer = ask(query)
            state = state.add(query, answer)
            live = yes if answer else no
            count += 1
            total += charge
            segments += len(query)
            listed += sum(b - a for a, b in query)
            peak = max(peak, charge)
        target = OUTCOMES[(live & -live).bit_length() - 1]
        valid(state.needs(self.frames)[:2] == (target, ()))
        valid(count <= 6 and total <= listed)
        return Visit(target, count, total, segments, listed - total, peak)

    def retrospective(self, z):
        """All static-order bills, after real decisions. Never used in plans()."""
        valid(self.initial >> z & 1)
        states = [self.initial]
        for x in range(1, 64):
            q = x & -x
            y = MASK[q.bit_length() - 1]
            states.append(states[x ^ q] & (y if z & q else ~y))
        features = np.zeros((64 * 6, 2), "i")
        for i, s in enumerate(states):
            for j, (_, _, _, v) in self.status(s)[0].items():
                features[i * 6 + j] = v[:2]
        return features[CELLS].sum(1)
