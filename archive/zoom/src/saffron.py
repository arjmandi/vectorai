"""Commitments, exact menu search and unmarked screen features. No human answer files."""

from dataclasses import dataclass

import numpy as np

from . import ginger_choose as earlier
from . import tarragon_place as stage
from .caraway_scope import Scope
from .chervil_field import METHODS
from .guten import WIDTHS, check
from .native import extension

BASE = earlier.LABELS.index("three_average_half_mixed_joint")
DIRECT = np.r_[earlier.DIRECT, stage.DIRECT]
POINTERS = (METHODS.index("average_half"), stage.RULE)
RATES = ("full", "warm")
SIMPLE = (
    "free",
    "crop",
    "plain_exact",
    "plain_contains",
    "plain_arithmetic",
    "plain_geometric",
    "order_arithmetic",
    "order_geometric",
)
MODELS = ("one", "solve")
LEGACY = "commitment"


def inside(z, bounds):
    a, b = bounds
    return ((z[:, :, 0] <= a) & (z[:, :, 1] >= b)).any(-1)


def retain(z, units):
    result = np.ones(len(z), bool)
    for a, b in units:
        result &= inside(z, (a, b))
    return result


def nesting(z):
    x, y = z[..., 0], z[..., 1]
    return (
        ((x[:, 1:, None, :] <= x[:, :-1, :, None]) & (y[:, 1:, None, :] >= y[:, :-1, :, None])).any(
            -1
        )
        | (x[:, :-1] < 0)
    ).all(axis=(1, 2))


def components(e, issued):
    return [u for j in POINTERS if (a := int(issued[j, 1])) >= 0 for u in e.unit[a]]


def promised(z, units):
    selected = []
    for a, b in units:
        if b > a and any(x <= a and b <= y for x, y in z):
            selected.append((a, b))
    return selected


def materialize(first, extra, new):
    x = earlier.merge(first, extra)
    out = np.full((len(DIRECT), 3, 6, 2), -1, dtype="i")
    out[: len(x)] = x
    out[len(x) :, :, :3] = new
    return out


@dataclass
class Menu:
    z: np.ndarray
    ptr: np.ndarray
    scale: np.ndarray
    wide: np.ndarray
    direct: np.ndarray
    first: np.ndarray
    pin: np.ndarray
    source: np.ndarray
    count: np.ndarray
    locked: np.ndarray

    @classmethod
    def make(cls, z0, guard, units, pointers, base=BASE, direct=DIRECT):
        """Keep whole words, at most three excerpts. Deduplicate after checking each width."""
        check(z0.shape == (len(direct), 3, 6, 2))
        n = len(guard.valid) - 1
        check((z0 >= -1).all() and (z0 <= n).all())
        check(nesting(z0[base : base + 1]).all())
        pieces = []
        sizes = [0]
        all_direct = []
        earlier = []
        pin = []
        keep = []
        counts = []
        locks = []
        for j in range(3):
            use = (z0[:, j, 3:, 0] < 0).all(1)
            check(use[base])
            y = z0[use, j, :3]
            z, inv = np.unique(y, return_inverse=True, axis=0)
            inv = inv.ravel()
            old = z0[base, j, :3]
            identical = (z == old).all((1, 2))
            check(identical.sum() == 1)
            origin = np.zeros(len(z), bool)
            np.logical_or.at(origin, inv, direct[use])
            promised_passage = promised(old, units)
            promised_pointer = promised(old, pointers)
            pins = retain(z, promised_pointer)
            coverage = retain(z, promised_passage)
            check(((z[:, :, 1] - z[:, :, 0]).sum(1) <= WIDTHS[j]).all())
            earlier.append(identical)
            pieces.append(z)
            sizes.append(sizes[-1] + len(z))
            all_direct.append(origin)
            pin.append(pins)
            keep.append(coverage & pins)
            counts.append(len(promised_passage))
            locks.append(len(promised_pointer))
        z = np.concatenate(pieces)
        ptr = np.array(sizes, dtype="i")
        scale = np.repeat(np.arange(3), np.diff(ptr))
        wide = guard.valid[z].all(axis=(1, 2))
        old = np.concatenate(earlier)
        source = np.concatenate(keep)
        check(np.all(source[old] & wide[old]))
        return cls(
            z,
            ptr,
            scale,
            wide,
            np.concatenate(all_direct),
            old,
            np.concatenate(pin),
            source,
            np.array(counts, dtype="i"),
            np.array(locks, dtype="i"),
        )

    def mask(self, condition):
        wide = self.wide
        if condition == "free":
            return np.ones(len(self.z), bool)
        if condition == "wide":
            return wide
        if condition == "pointer":
            return wide & self.pin
        if condition == "all":
            return wide & self.source
        if condition == "restricted":
            return wide & self.source & (self.direct | self.first)
        raise ValueError(condition)

    def choose(self, score, ok, nested=True):
        check(score.shape == ok.shape and len(score) == len(self.z))
        if nested:
            result = extension("saffron").solve(self.z, self.ptr, score, ok)
            check(nesting(self.z[result]).all())
        else:
            ids = []
            for a, b in zip(self.ptr[:-1], self.ptr[1:], strict=True):
                ids.append(a + np.where(ok[a:b], score[a:b], -np.inf).argmax(0))
            result = np.stack(ids, axis=1)
        check(ok[result, np.arange(result.shape[0])[:, None]].all())
        return result

    @classmethod
    def from_entry(cls, z, e, issued):
        guard = Scope.make(e.bits, "wide")
        units = e.ids.searchsorted(e.cs[:, :2])
        return cls.make(z, guard, units, components(e, issued))


def signals(s, beta):
    keys = (
        "free",
        "crop",
        "plain_exact",
        "plain_contains",
        "plain_arithmetic",
        "plain_geometric",
        "order_arithmetic",
        "order_geometric",
    )
    for tag, v in s.simple(beta):
        if tag in keys:
            yield tag, v
    law, prior, base = s.fit(beta)
    yield "one", s.expand(law.one, prior, base)
    yield "solve", s.expand(law.mass, prior, base)


def normalize(v):
    return v / v.sum() if v.sum() > 0 else v


def interval_mass(z, s):
    scores = {}
    for t, beta in zip(RATES, (1.0, 0.5), strict=True):
        for tag, v in signals(s, beta):
            scores[t + "_" + tag] = v
    weight = np.stack(list(scores.values()), 1)
    mass = weight.sum(0)
    hits = extension("saffron").covered(z, s.where, weight)
    # A multi-part answer may be fully visible even if a gap is absent.
    for j, u in enumerate(s.units):
        if len(u) > 1:
            ix = s.addr[j]
            a, b = s.where[ix, :2]
            check(a == u[0][0] and b == u[-1][1])
            extra = retain(z, u) & ~inside(z, (a, b))
            hits[extra] += weight[ix]
    check((hits >= 0).all() and (hits <= mass + 1.0e-9 * (1 + mass)).all())
    p = hits / np.where(mass > 0, mass, 1)
    return {name: p[:, j] for j, name in enumerate(scores)}


def measured(e, issued, m, s):
    z = m.z
    n = len(z)
    a, b = z[:, :, 0], z[:, :, 1]
    widths = np.asarray(WIDTHS)[m.scale]
    lengths = b - a
    useful = a >= 0
    features = dict(
        price=lengths.sum(1) / widths,
        largest=lengths.max(1) / widths,
        runs=useful.sum(1) / 3,
        tiny=((lengths <= 4) & useful).sum(1) / 3,
        earlier=m.first.astype(float),
        fractional=(lengths**2).sum(1) / widths**2,
    )
    for k, j in enumerate(POINTERS):
        u = int(issued[j, 1])
        features[f"p{k}"] = retain(z, e.unit[u]).astype(float) if u >= 0 else np.zeros(n)
    pc = e.pc.mean(1, dtype=float)
    for name, i, k in (("parent", 1, 0), ("crop", 3, 1)):
        lo, hi = e.src[:, i : i + 2].T
        x = np.maximum(0, np.minimum(b[:, :, None], hi) - np.maximum(a[:, :, None], lo)).sum(1)
        size = hi - lo
        complete = (x == size) & (size > 0)
        fraction = x / np.maximum(size, 1)
        for tag, w in (("learned", pc[:, k]), ("original", e.prob.mean(1, dtype=float))):
            score = normalize(np.asarray(w, float))
            features[name + "_" + tag + "_full"] = complete @ score
            features[name + "_" + tag + "_part"] = fraction @ score
    features.update(interval_mass(z, s))
    names = tuple(features)
    table = np.column_stack(list(features.values()))
    check(
        table.shape == (n, len(names))
        and np.isfinite(table).all()
        and (table >= -1.0e-10).all()
        and (table <= 1 + 1.0e-9).all()
    )
    return names, table


TARGETS = ("text", "long", "both")
PENALTIES = (1.0e-4, 1.0e-3, 1.0e-2)
KERNELS = ("direct", "expanded")
# The first target is the primary one. All weights act on outcomes with the same denominator.
REWARDS = {
    "text": (1.0, 0.0, 0.0),
    "long": (0.0, 1.0, 0.0),
    "both": (0.0, 0.0, 1.0),
    "shared": (1.0, 0.1, 0.2),
}
CONDITIONS = ("all", "wide", "free", "pointer", "restricted")
PRIMARY = "fit_expanded_0_text_all_keep"
FIXED = "full_solve_all_keep"


def moments(m, x, y):
    # Within each request and width: half the expected difference-product over
    # two independent uniform menu choices equals their centered cross moment.
    check(y.shape == (len(x), len(TARGETS)))
    z = np.column_stack([x, y])
    h = np.zeros((z.shape[1], z.shape[1]))
    for a, b in zip(m.ptr[:-1], m.ptr[1:], strict=True):
        t = z[a:b] - z[a:b].mean(0)
        h += t.T @ t / (3 * len(t))
    return h


def train(h, keys):
    p = len(keys)
    check(h.shape == (p + 3, p + 3) and np.isfinite(h).all())
    base = np.array([not k.endswith("_solve") for k in keys])
    check(base.sum() == p - 2)
    result = np.zeros((len(KERNELS), len(PENALTIES), p, 3))
    for j, use in enumerate((base, np.ones(p, bool))):
        for i, reg in enumerate(PENALTIES):
            a = h[:p, :p][np.ix_(use, use)] + reg * np.eye(sum(use))
            b = h[:p, p:][use]
            fit = np.linalg.solve(a, b)
            check(np.abs(a @ fit - b).max() < 1.0e-10)
            result[j, i, use] = fit
    return result


def slate(keys):
    for j, k in enumerate(keys):
        if k.startswith(("full_", "warm_")):
            yield k, not k.endswith("_solve"), j
    for j, model in enumerate(KERNELS):
        for i in range(len(PENALTIES)):
            for name in REWARDS:
                if i and name != "text":
                    continue
                yield f"fit_{model}_{i}_{name}", j == 0, (j, i, name)


@dataclass(frozen=True)
class Decision:
    score: str
    direct: bool
    condition: str
    keep: bool
    index: int

    @property
    def name(self):
        return self.score + "_" + self.condition + ("_keep" if self.keep else "_free")


def plan(keys):
    for j, (name, direct, _) in enumerate(slate(keys)):
        for mask in CONDITIONS:
            if mask == "restricted" and not direct:
                continue
            if mask in ("pointer", "restricted") and name not in (
                "full_solve",
                "warm_solve",
                "full_one",
                "warm_one",
                "fit_expanded_0_text",
                "fit_direct_0_text",
            ):
                continue
            yield Decision(name, direct, mask, True, j)
            if mask in ("all", "wide", "free"):
                yield Decision(name, direct, mask, False, j)


def rank(keys, x, fit):
    score = []
    for _, _, idx in slate(keys):
        if isinstance(idx, int):
            s = x[:, idx]
        else:
            j, i, name = idx
            s = x @ (fit[j, i] @ REWARDS[name])
        score.append(s)
    return np.column_stack(score)


def optimize(m, options, score):
    winner = np.full((len(options) + 1, 3), -1, "i")
    winner[0] = np.flatnonzero(m.first)
    allowed = {t: m.mask(t) for t in CONDITIONS}
    for keep in (False, True):
        idx = [j for j, t in enumerate(options) if t.keep == keep]
        value = score[:, [options[j].index for j in idx]]
        ok = np.column_stack([allowed[options[j].condition] for j in idx])
        winner[np.array(idx) + 1] = m.choose(value, ok, keep)
    check((winner >= 0).all())
    return winner


def flags(options):
    return dict(
        names=np.asarray([LEGACY] + [t.name for t in options]),
        direct=np.array([False] + [t.direct for t in options]),
        nested=np.array([True] + [t.keep for t in options]),
        wide=np.array([True] + [t.condition != "free" for t in options]),
        safe=np.array([True] + [t.condition in ("all", "restricted") for t in options]),
        pointer=np.array(
            [True] + [t.condition in ("all", "restricted", "pointer") for t in options]
        ),
        limited=np.array([False] + [t.condition == "restricted" for t in options]),
    )
