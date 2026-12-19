"""Recover differences in exact containment grades without locating the evidence."""

from dataclasses import dataclass
from random import Random

from .anemone import inside, valid
from .anemone_many import minimal


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def flag(indices):
    x = 0
    for i in indices:
        x |= 1 << i
    return x


def maximal_negative(pages, spans):
    """Output maximal nonempty intervals containing no occurrence."""
    hits = minimal(spans)
    for p, q in pages:
        left = p
        for a, b in hits:
            if p <= a < q:
                valid(left <= a < b <= q)
                if left < b - 1:
                    yield left, b - 1
                left = a + 1
        if left < q:
            yield left, q


def cover(required, options):
    """Interval stabbing in the ordered list of undominated negative probes."""
    if not required:
        return 0
    # Keep inclusion-maximal options by processing the earliest starts first.
    high = -1
    candidates = []
    for a, b in sorted(options, key=lambda p: (p[0], -p[1])):
        if b > high:
            candidates.append((a, b))
            high = b
    # The latest possible candidate has the latest starting point at most u.
    chosen = []
    for u, v in sorted(required):
        if chosen and inside((u, v), chosen[-1]):
            continue
        x = next((x for x in reversed(candidates) if x[0] <= u), None)
        if x is None or x[1] < v:
            return None
        chosen.append(x)
    return len(chosen)


def min_yes(required, candidates):
    """Set cover over at most six display bits, independent of book length."""
    dp = {0: 0}
    for c in set(candidates):
        if c & required:
            for prev, n in tuple(dp.items()):
                x = prev | (c & required)
                dp[x] = min(dp.get(x, n + 1), n + 1)
    return dp.get(required)


def status(m, yes, no):
    return -1 if m & yes else m & ~no


def unresolved(frames, yes, no, separate=False):
    """All runs belonging to a still relevant and uncertain grade."""
    k = len(frames) // 2
    work = 0
    for j in range(k):
        a = status(frames[j], yes, no)
        b = status(frames[k + j], yes, no)
        if separate or a != b:
            work |= max(0, a) | max(0, b)
    return work


def answer(frames, yes, no):
    valid(not unresolved(frames, yes, no) and not yes & no)
    known = [int(bool(x & yes)) for x in frames]
    k = len(frames) // 2
    return tuple(a - b for a, b in zip(known[:k], known[k:], strict=True))


@dataclass(frozen=True)
class Labels:
    runs: tuple
    frames: tuple
    entails: tuple
    excludes: tuple

    @classmethod
    def make(cls, frames):
        valid(len(frames) > 0 and len(frames) % 2 == 0)
        runs = tuple(dict.fromkeys(x for f in frames for x in f))
        valid(all(0 <= a < b for a, b in runs))
        for f in frames:
            valid(all(b <= u for (a, b), (u, v) in zip(f, f[1:], strict=False)))
        masks = tuple(flag(runs.index(x) for x in f) for f in frames)
        entails = tuple(flag(j for j, r in enumerate(runs) if inside(x, r)) for x in runs)
        excludes = tuple(flag(j for j, r in enumerate(runs) if inside(r, x)) for x in runs)
        return cls(runs, masks, entails, excludes)

    def known(self, spec):
        yes = flag(i for i, x in enumerate(self.runs) if any(inside(p, x) for p in spec.hit))
        no = flag(i for i, x in enumerate(self.runs) if not spec.free.applies(x))
        valid(not (yes & no))
        return yes, no

    def choose(self, policy, ask, state=(0, 0), seed=0):
        """Decisions have access to observations only through ask and previously paid bits."""
        yes, no = state
        order = list(range(len(self.runs)))
        separate = policy == "separate"
        lengths = [b - a for a, b in self.runs]
        if policy == "random":
            Random(seed).shuffle(order)
        elif policy in ("long", "short"):
            order.sort(key=lengths.__getitem__, reverse=policy == "long")
        else:
            valid(policy in ("first", "separate", "balanced", "worst"))
        taken = []
        while required := unresolved(self.frames, yes, no, separate):
            valid(not required & (yes | no))
            if policy in ("balanced", "worst"):

                def value(i, yes=yes, no=no):
                    a = unresolved(self.frames, yes | self.entails[i], no).bit_count()
                    b = unresolved(self.frames, yes, no | self.excludes[i]).bit_count()
                    key = (max(a, b), a + b) if policy == "worst" else (a + b, max(a, b))
                    return *key, lengths[i], i

                i = min(bits(required), key=value)
            else:
                i = next(i for i in order if required & (1 << i))
            taken.append(i)
            if ask(self.runs[i]):
                yes |= self.entails[i]
            else:
                no |= self.excludes[i]
            valid(not yes & no)
        return answer(self.frames, yes, no), tuple(self.runs[i] for i in taken)

    def options(self, target):
        """Every sufficient transcript satisfies at least one of these covers."""
        k = len(self.frames) // 2
        valid(len(target) == k)
        opts = {(0, 0)}
        for j, t in enumerate(target):
            a, b = self.frames[j], self.frames[j + k]
            if t == 1:
                group = [(1 << j, b)]
            elif t == -1:
                group = [(1 << (j + k), a)]
            else:
                valid(t == 0)
                group = [((1 << j) | (1 << (j + k)), 0), (0, a ^ b)]
            opts = {(c | e, d | f) for c, d in opts for e, f in group}
        return opts

    def certificate(self, target, sources, blocks, state=(0, 0)):
        """An after-the-fact minimum. Never used to choose a probe."""
        wins, losses = state

        def covers(z):
            return flag(j for j, m in enumerate(self.frames) if m & z)

        got = covers(wins)
        available = [
            covers(flag(i for i, v in enumerate(self.runs) if inside(x, v))) for x in sources
        ]
        costs = []
        blocks = tuple(blocks)
        for required, refute in self.options(target):
            p = min_yes(required & ~got, available)
            if p is None or refute & wins:
                continue
            n = cover([self.runs[i] for i in bits(refute & ~losses)], blocks)
            if n is not None:
                costs.append(n + p)
        valid(costs)
        return min(costs)
