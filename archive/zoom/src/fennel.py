"""Allocate protected source words from the joint law of answer and support. No labels."""

from dataclasses import dataclass

import numpy as np

from .caraway_scope import Scope
from .chervil_field import METHODS, Law, geometry
from .guten import WIDTHS, check
from .native import extension

LAWS = tuple(
    f"{a}_{b}"
    for a in ("direct", "field", "average")
    for b in ("independent", "product", "one", "half")
    if not (a == "average" and b == "one")
) + ("field_strong",)
EXTRA = ("direct_independent", "field_half", "average_half")
ANCHORS = (
    "top",
    "bm25_fit",
    "context",
    "transfer",
    "raw_16",
    "margin_16",
    "rawprior_16",
    "marginprior_16",
    "direct_score",
    "direct_joint",
    "field_score",
    "field_joint",
    "field_half",
    "average_half",
)
PAY = {
    # short, whole source, fraction of source, padding
    "literal": (1.0, 0.0, 0.0, 0),
    "mixed": (1.0, 0.1, 0.2, 0),
    "halo": (1.0, 1.0, 0.25, 3),
    "whole": (0.0, 1.0, 0.0, 0),
    "blocks": (0.0, 0.0, 1.0, 0),
}
FAMILY = ("field_half", "field_strong", "average_half")


@dataclass(frozen=True)
class Policy:
    law: str
    task: str
    nested: bool

    @property
    def slots(self):
        return 1 if self.task in ("answer", "source", "single") else 3

    @property
    def guard(self):
        return "cue" if self.task == "cue" else "wide"

    @property
    def name(self):
        return self.law + "_" + self.task + ("_keep" if self.nested else "_free")

    @property
    def control(self):
        return self.law not in FAMILY or self.task in ("answer", "source")

    @property
    def candidate(self):
        return not self.control and self.nested and self.slots == 3 and self.guard == "wide"

    @property
    def index(self):
        return METHODS.index(self.law)


def inventory():
    for law in LAWS:
        tasks = ["literal", "mixed", "halo"]
        if law in EXTRA:
            tasks += ["whole", "blocks", "contains", "single", "cue", "unpinned"]
        for task in tasks:
            for nested in (True, False):
                yield Policy(law, task, nested)
    for law in ANCHORS:
        for task in ("answer", "source"):
            yield Policy(law, task, True)


POLICIES = tuple(inventory())
NAMES = tuple(p.name for p in POLICIES)
INDEX = np.array([p.index for p in POLICIES], "i")
NESTED = np.array([p.nested for p in POLICIES])
CUE = np.array([p.guard == "cue" for p in POLICIES])


def covered(page, prior):
    # Runs here are already merged, sorted and disjoint.
    return all(any(a <= u and v <= b for a, b in page) for u, v in prior)


def normalized(x):
    return x / x.sum() if len(x) and x.sum() > 0 else x


def marginals(law, rule):
    pair, _, _ = law.measures(rule)
    return normalized(pair.sum(0)[:-3]), normalized(pair.sum(1)[:-1])


def hull(unit):
    return unit[0][0], unit[-1][1]


class Ledger:
    def __init__(self, e, guard, ids):
        self.scope = s = Scope.make(e.bits, guard)
        self.n = len(e.w)
        self.room = [(0, self.n)]
        self.valid = cuts = np.flatnonzero(s.valid).astype("i")
        self.page = extension("fennel").Page(cuts.tolist())
        self.atoms = {}
        self.short = [hull(t) for t in e.unit]
        self.long = [(int(a), int(b)) for _, a, b, _, _ in e.src]
        self.protected = [s.close(*t) for t in self.short]
        self.full = [s.close(a, b) if b > a else None for a, b in self.long]
        self.keys = {}
        for d in (0, 3):
            self.keys[d] = [
                s.close(max(0, self.short[i][0] - d), min(self.n, self.short[i][1] + d))
                for i in ids
            ]
        self.blocks = []
        for a, b in self.long:
            parts = []
            count = min(b - a, 8)
            for i in range(count):
                lo = a + (b - a) * i // count
                hi = a + (b - a) * (i + 1) // count
                parts.append((s.close(lo, hi), (hi - lo) / (b - a)))
            self.blocks.append(parts)

    def pin(self, index):
        j = int(index[1])
        if j >= 0:
            a, b = self.protected[j]
            if b - a <= WIDTHS[0]:
                return [(a, b)]
        return []

    def nearest(self, center, budget):
        """One legal atom. Ties at equal distance go to the left."""
        if budget not in self.atoms:
            self.atoms[budget] = np.flatnonzero(np.diff(self.valid) <= budget).astype("i")
        idx = self.atoms[budget]
        if len(idx) == 0:
            return []
        at = int(self.valid.searchsorted(center, side="right")) - 1
        i = int(idx.searchsorted(at))
        options = []
        for j in (i - 1, i):
            if 0 <= j < len(idx):
                a, b = map(int, self.valid[idx[j] : idx[j] + 2])
                options.append((max(0, a - center, center + 1 - b), a, b))
        _, u, v = min(options)
        return [(u, v)]

    def center(self, choice, source=False):
        a, b = map(int, choice)
        if b >= 0 and not source:
            x, y = self.short[b]
        elif a >= 0:
            x, y = self.long[a]
        else:
            return 0
        return (x + max(x, y - 1)) // 2

    def money(self, task, mass):
        short, long = mass
        q, p, r, h = PAY.get(task, PAY["mixed"])
        events = {}

        def add(t, w):
            if t and t[1] - t[0] <= WIDTHS[-1] and w > 0:
                events[t] = events.get(t, 0.0) + w

        if q:
            for t, w in zip(self.keys[h], short, strict=True):
                add(t, q * w)
        if p:
            for t, w in zip(self.full, long, strict=True):
                add(t, p * w)
        if r:
            for row, w in zip(self.blocks, long, strict=True):
                for t, c in row:
                    add(t, r * w * c)
        return list(events), list(events.values())

    def decorate(self, cores, nested):
        shown = [None] * len(WIDTHS)
        room = self.room
        for i in range(len(WIDTHS) - 1, -1, -1):
            shown[i] = self.page.fill(cores[i], room, WIDTHS[i])
            if nested:
                room = shown[i]
        return shown

    def anchor(self, source, choice, pin):
        center = self.center(choice, source)
        i, j = map(int, choice)
        target = self.full[i] if source and i >= 0 else self.protected[j] if j >= 0 else None
        cores = []
        current = pin
        for width in WIDTHS:
            if target:
                a, b = target
                for x, y in current:
                    a = min(a, x)
                    b = max(b, y)
                if b - a <= width:
                    current = [(a, b)]
            if not current:
                current = self.nearest(center, width)
            cores.append(current)
        return self.decorate(cores, True)

    def optimize(self, policy, choice, pin, mass):
        if policy.task == "unpinned":
            pin = []
        intervals, reward = self.money(policy.task, mass)
        run = extension("fennel").best
        free = run(intervals, reward, pin, WIDTHS, policy.slots)
        center = self.center(choice)
        nested = []
        prev = pin
        for j, width in enumerate(WIDTHS):
            if not free[j]:
                free[j] = self.nearest(center, width)
            current = free[j]
            if not covered(current, prev):
                current = run(intervals, reward, prev, [width], policy.slots)[0]
            prev = current
            nested.append(current)
        return self.decorate(nested, True), self.decorate(free, False)


def panels(e, raw, issued):
    check(raw.shape == issued.shape == (len(METHODS), 2))
    structure = geometry(e)
    ledgers = {k: Ledger(e, k, structure[1][:-3]) for k in ("cue", "wide")}
    outcomes = []
    masses = {}
    models = {}
    for policy in POLICIES:
        if not policy.nested:
            continue
        page = ledgers[policy.guard]
        t = policy.index
        pin = page.pin(issued[t])
        if policy.task in ("source", "answer"):
            outcomes.append(page.anchor(policy.task == "source", raw[t], pin))
            continue
        tag, rule = policy.law.split("_")
        key = (tag, int(policy.task == "contains"))
        if key not in models:
            models[key] = Law.make(e, tag, structure, key[1])
        if (key, rule) not in masses:
            masses[key, rule] = marginals(models[key], rule)
        outcomes.extend(page.optimize(policy, raw[t], pin, masses[key, rule]))
    check(len(outcomes) == len(POLICIES))
    return outcomes, ledgers


def pack(outcomes):
    z = np.full((len(outcomes), len(WIDTHS), 3, 2), -1, "i")
    for j, levels in enumerate(outcomes):
        for k, runs in enumerate(levels):
            if runs:
                z[j, k, : len(runs)] = runs
    return z


def audit(z, ids, wide, cue):
    """Independently check the packed display, indices and monotone visibility."""
    check(z.shape == (len(POLICIES), len(WIDTHS), 3, 2))
    a, b = z[..., 0], z[..., 1]
    exists = a >= 0
    check((a[~exists] == -1).all() and (b[~exists] == -1).all())
    check((a[exists] < b[exists]).all() and (b <= len(ids)).all())
    check(
        ((b[..., :-1] < a[..., 1:]) | ~exists[..., 1:]).all()
        and (exists[..., :-1] | ~exists[..., 1:]).all()
    )
    used = (b - a).sum(-1)
    check((used <= WIDTHS).all())
    check((exists.sum(-1) <= np.array([p.slots for p in POLICIES])[:, None]).all())
    check(cue.valid[z].all() and wide.valid[z[~CUE]].all())
    cuts = z[(z > 0) & (z < len(ids))]
    check((ids[cuts - 1] < ids[cuts]).all())
    kept = (
        ((a[:, 1:, None, :] <= a[:, :-1, :, None]) & (b[:, 1:, None, :] >= b[:, :-1, :, None])).any(
            -1
        )
        | ~exists[:, :-1]
    ).all(-1)
    check(kept[NESTED].all())
    return used, exists.sum(-1), kept, ~wide.valid[z].all(axis=(-1, -2))
