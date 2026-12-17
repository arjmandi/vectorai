"""Sharp reference completions for four levels of information about one proposed bag."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import lcm

from .rowan import check

NAMES = ("mean", "overlap", "covered", "all")


def bag(items):
    return tuple(sorted(items))


def atoms(row):
    seen = {}
    out = []
    for word in row:
        seen[word] = seen.get(word, 0) + 1
        out.append((word, seen[word]))
    return tuple(out)


def valid(row, k):
    return (
        isinstance(row, tuple) and len(row) <= k and all(isinstance(z, int) and z >= 0 for z in row)
    )


def distinct(p, k):
    for b in range(1, k + 1):
        for c in range(min(b, p) + 1):
            if (b, c) != (p, p):
                yield b, c


@dataclass
class Study:
    k: int
    a: tuple
    rows: dict
    histogram: dict
    seen: dict
    weight: int
    unit: int
    fresh: int

    @classmethod
    def make(cls, k, a, rows):
        check(isinstance(k, int) and k >= 1 and valid(a, k) and a and rows)
        law = Counter()
        for row, v in rows.items():
            check(valid(row, k) and type(v) is int and v >= 0)
            if v:
                law[bag(row)] += v
        check(law)
        prop = bag(a)
        sa = set(atoms(prop))
        hist = Counter()
        inside = defaultdict(Counter)
        top = prop[-1]
        for x, v in law.items():
            t = atoms(x)
            n = len(x)
            if n:
                top = max(top, x[-1])
            hist[n, len(sa.intersection(t))] += v
            for u in t:
                inside[u][n] += v
        return cls(
            k,
            prop,
            dict(law),
            dict(hist),
            dict(inside),
            sum(law.values()),
            lcm(*range(1, 2 * k + 1)),
            top + 1,
        )

    def totals(self):
        m = [0] * (self.k + 1)
        s = [0] * (self.k + 1)
        for (r, t), v in self.histogram.items():
            m[r] += v
            s[r] += v * t
        return m, s

    def inside(self, all_words):
        if all_words:
            return self.seen
        return {u: self.seen.get(u, {}) for u in atoms(self.a)}

    def profile(self, b, all_words=False):
        check(1 <= b <= self.k)
        return {
            u: sum(2 * w * (self.unit // (b + r)) for r, w in lengths.items())
            for u, lengths in self.inside(all_words).items()
        }

    def own(self):
        return sum(self.profile(len(self.a)).values())

    def marginal(self, level):
        check(level in NAMES)
        if level == "mean":
            return self.totals()
        elif level == "overlap":
            return self.histogram
        return self.histogram, self.inside(level == "all")

    def completion(self, level):
        """One law giving the worst score simultaneously for all rival sizes."""
        out = Counter()

        def add(row, r, w):
            if w:
                out[bag(tuple(row) + (self.fresh,) * (r - len(row)))] += w

        if level == "mean":
            m, s = self.totals()
            for r, amount in enumerate(m):
                if amount:
                    t, u = divmod(s[r], amount)
                    add(self.a[:t], r, amount - u)
                    add(self.a[: t + 1], r, u)
        elif level == "overlap":
            for (r, t), val in self.histogram.items():
                add(self.a[:t], r, val)
        elif level == "covered":
            a = Counter(self.a)
            for x, v in self.rows.items():
                add(tuple((a & Counter(x)).elements()), len(x), v)
        else:
            check(level == "all")
            return self.rows.copy()
        return dict(out)

    def best_known(self, b):
        score = self.profile(b, True)
        a = Counter(self.a)
        z = self.fresh
        universe = set(atoms(self.a)) | set(score) | {(z, j) for j in range(1, b + 1)}
        priority = sorted(universe, key=lambda u: (-score.get(u, 0), u[1] > a[u[0]], u))
        answer = bag(u for u, _ in priority[:b])
        value = sum(score.get(u, 0) for u in priority[:b])
        if answer != self.a:
            return value, answer
        # The best distinct answer has to respect prefixes even in the event of a tie.
        words = {u for u, _ in universe}
        gain, x, y = max(
            (score.get((y, a[y] + 1), 0) - score.get((x, a[x]), 0), x, y)
            for x in a
            for y in words
            if x != y
        )
        check(gain <= 0)
        left = list(self.a)
        left.remove(x)
        return value + gain, bag(left + [y])

    def worst(self, level):
        check(level in NAMES)
        if level == "all":
            return max(self.best_known(b) for b in range(1, self.k + 1))
        m, s = self.totals()
        best = -1
        rival = ()
        for b in range(1, self.k + 1):
            if level == "covered":
                score = self.profile(b)
                order = sorted(score, key=lambda u: (-score[u], u))
                ranking = [u for u, _ in order]
                inside = [0]
                for u in order:
                    inside.append(inside[-1] + score[u])
            else:
                ranking = self.a
            discount = [2 * (self.unit // (r + b)) for r in range(self.k + 1)]
            for c in range(min(len(self.a), b) + 1):
                if b == c == len(self.a):
                    continue
                if level == "mean":
                    v = sum(
                        discount[r] * (min(c * w, s[r]) + min((b - c) * w, r * w - s[r]))
                        for r, w in enumerate(m)
                    )
                elif level == "overlap":
                    v = sum(
                        discount[r] * (min(c, t) + min(b - c, r - t)) * w
                        for (r, t), w in self.histogram.items()
                    )
                else:
                    v = inside[c] + sum(
                        discount[r] * min(b - c, r - t) * w for (r, t), w in self.histogram.items()
                    )
                if v > best:
                    best = v
                    rival = bag(tuple(ranking[:c]) + (self.fresh,) * (b - c))
        check(best >= 0 and rival and rival != self.a)
        return best, rival

    def direct(self, row):
        check(valid(row, self.k) and row)
        a = Counter(row)
        return sum(
            2 * sum((a & Counter(x)).values()) * (self.unit // (len(x) + len(row))) * w
            for x, w in self.rows.items()
        )

    def audit(self):
        own = self.own()
        check(self.direct(self.a) == own)
        last = self.unit * self.weight
        out = []
        for level in NAMES:
            high, b = self.worst(level)
            witness = Study.make(self.k, self.a, self.completion(level))
            check(witness.marginal(level) == self.marginal(level) and witness.weight == self.weight)
            check(b != self.a and last >= high >= 0 and witness.direct(b) == high)
            check(witness.own() == own)
            out.append((high, b))
            last = high
        return out
