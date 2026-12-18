"""Separate early exits from cheaper logical questions about shared or divergent pieces."""

from dataclasses import dataclass

from .anemone import inside, valid
from .crocus import CAP, UNITS, Evidence, maxima, price, words
from .crocus_orders import MASK, OUTCOMES, Visit
from .native import extension

PIECE = 1
SHARED = 2
DISPUTE = 4
FULL = PIECE | SHARED | DISPUTE
MENUS = dict(
    screen=0,
    pieces=PIECE,
    shared=PIECE | SHARED,
    differences=PIECE | DISPUTE,
    first=FULL,
    full=FULL,
)
NAMES = tuple(k + "_" + m for k in MENUS for m in UNITS)


def intersection(a, b):
    return maxima((max(x, u), min(y, v)) for x, y in a for u, v in b if max(x, u) < min(y, v))


def either(a, b):
    """Residual needed to establish an equal result with a negative answer."""
    return tuple(r for r in a if not any(inside(r, v) for v in b))


def combined(seq, how):
    completed = set()
    for a in seq:
        new = {how(a, b) for b in completed}
        if how is intersection:
            yield from (x for x in new if x and x not in completed)
        else:
            yield from (x for x in {a, *new} if x and x not in completed)
        completed.update(new)
        completed.add(a)


def merge(a, b):
    return maxima((*a, *b))


def candidates(state, frames):
    delta, need, status = state.needs(frames)
    if not need:
        return {}
    queries = {}

    def add(q, c):
        if q and q is not True:
            action = state.status(q)
            if action and action is not True and words(action) <= CAP:
                queries[action] = queries.get(action, 0) | c

    def cut(q, c):
        for r in q:
            add((r,), c)

    active = tuple(sorted({status[i] for i in need}))
    for q in active:
        cut(q, PIECE)
    for q in combined(active, intersection):
        add(q, SHARED)
        cut(q, SHARED)
    diff = []
    for j, d in enumerate(delta):
        if d is not None:
            continue
        if j in need and j + 3 in need:
            a, b = status[j], status[j + 3]
            q = merge(either(a, b), either(b, a))
        else:
            q = status[j if j in need else j + 3]
        valid(q and q is not True)
        diff.append(q)
    for q in combined(diff, merge):
        add(q, DISPUTE)
    for q in status:
        if q and q is not True:
            queries.pop(q, None)
    return dict(sorted(queries.items()))


def atom_list(loc, w):
    out = {}
    for (a, b), m in zip(loc, w, strict=True):
        if m:
            t = int(a), int(b)
            out[t] = out.get(t, 0) + int(m)
    valid(out and min(out.values()) > 0)
    return tuple((a, b, m) for (a, b), m in sorted(out.items()))


@dataclass(frozen=True)
class Decision:
    query: tuple
    price: int
    mass: int
    old: int
    new: int
    more: int
    kind: int
    yes: int
    no: int


class Planner:
    def __init__(self, frames, atoms):
        self.frames = frames
        self.atoms = atoms
        self.computed = 0
        self.queries = 0
        self.table = {}
        self.work = extension("zinnia").decisions

    def choose(self, state):
        if state in self.table:
            return self.table[state]
        self.computed += 1
        menu = candidates(state, self.frames)
        self.queries += len(menu)
        w, mass, fixed, _, which, lines = self.work(
            self.frames, state.clauses, state.negative, tuple(menu), self.atoms
        )
        delta, need, status = state.needs(self.frames)
        if not need:
            valid(which == [-1] * 3 and delta == OUTCOMES[(w & -w).bit_length() - 1])
            self.table[state] = (w, delta, {})
            return self.table[state]
        valid(min(which) >= 0)
        sizes = [words(q) for q in menu]
        choices = {}
        for i, j in enumerate(which):
            query = status[j]
            valid(query and query is not True)
            base = Decision(
                query,
                price(1, words(query))[i],
                mass,
                fixed[i],
                fixed[i],
                len(menu),
                0,
                w & MASK[j],
                w & ~MASK[j],
            )
            valid(base.yes and base.no and base.old >= base.price * mass)
            updates = []
            for (q, k), size, (yes, no, _, values) in zip(menu.items(), sizes, lines, strict=True):
                if values[i] < fixed[i]:
                    rate = price(1, size)[i]
                    v = Decision(q, rate, mass, fixed[i], values[i], len(menu), k, yes, no)
                    valid(mass and values[i] >= mass * rate)
                    updates.append(((values[i], rate, size, len(q), q), v))
            updates.sort(key=lambda t: t[0])
            for mask in set(MENUS.values()):
                choices[mask, i] = next((v for key, v in updates if v.kind & mask), base)
        self.table[state] = (w, delta, choices)
        return self.table[state]

    def run(self, mode, h, ask):
        cap = pieces = listed = cost = count = extra = off = potential = 0
        by = [0] * 3
        state = Evidence()
        seen = set()
        predicted = None
        while True:
            w, delta, moves = self.choose(state)
            if predicted is not None:
                valid(w == predicted)
            if not moves:
                break
            mask = 0 if mode == "first" and count else MENUS[mode]
            pick = moves[mask, h]
            q = pick.query
            valid(q not in seen and state.status(q) == q and pick.new <= pick.old)
            seen.add(q)
            if pick.kind:
                extra += 1
                for j, feature in enumerate((PIECE, SHARED, DISPUTE)):
                    by[j] += int(bool(feature & pick.kind & mask))
            off += int(pick.mass == 0)
            potential += pick.more
            length = words(q)
            valid(0 < length <= CAP)
            cost += length
            pieces += len(q)
            listed += sum(b - a for a, b in q)
            cap = max(cap, length)
            count += 1
            reply = ask(q)
            predicted = pick.yes if reply else pick.no
            state = state.add(q, reply)
        valid(state.needs(self.frames)[:2] == (delta, ()))
        result = Visit(delta, count, cost, pieces, listed - cost, cap)
        return result, dict(
            changes=extra,
            single=by[0],
            intersection=by[1],
            dispute=by[2],
            off=off,
            potential=potential,
        )
