"""Build competing memories in one process. Charge every dependency to each deployment."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_build import timed
from .folio_cache import compact, low_precision, prioritize, validate
from .folio_fit import Fit, addresses, tile
from .folio_reader import calibrate, prefill, restore, sample_positions
from .orbit_first import select_guard
from .orbit_fit import project, synthesize, transport
from .spine_read import Exit
from .spine_state import fit, probes, record


@dataclass(frozen=True)
class Write:
    name: str
    source: str
    size: int
    rule: str = "peak"
    method: str = "raw"
    radial: bool = False

    def __post_init__(self):
        if (
            not self.name
            or self.size < 1
            or self.rule not in ("peak", "mean", "keydiff", "stride", "trail")
        ):
            raise ValueError("Check writer")
        if self.rule in ("peak", "mean"):
            if self.source not in ("future", "old", "repeat"):
                raise ValueError("Missing query distribution")
        elif self.source != "none" or self.method != "raw":
            raise ValueError("A simple selection has no calibration")
        if self.method not in ("raw", "response", "slope", "pair") or (
            self.radial and (self.method not in ("slope", "pair") or self.rule != "peak")
        ):
            raise ValueError("Unknown estimator")


@dataclass(frozen=True)
class Fold:
    name: str
    parent: str
    method: str
    tangent: bool = False

    def __post_init__(self):
        if (
            not self.name
            or not self.parent
            or self.method not in ("drop", "fold", "query", "paired")
        ):
            raise ValueError("Check projection")


@dataclass(frozen=True)
class Route:
    name: str
    parent: str
    exit: Exit

    def __post_init__(self):
        if not self.name or not self.parent or self.parent in ("native", "blank"):
            raise ValueError("Route needs the immutable prefix")


@dataclass(frozen=True)
class Frame:
    banks: list
    stages: tuple
    updates: list | None = None
    route: Exit | None = None
    path: object | None = None

    def __post_init__(self):
        if not self.banks or len(set(self.stages)) != len(self.stages):
            raise ValueError("No memory or duplicated charge")
        if self.updates is not None and len(self.updates) != len(self.banks):
            raise ValueError("Missing correction")

    def bytes(self):
        # Size of the reusable arrays required for this method alone. An overestimate for
        # early exits, since the current implementation physically keeps the parent bank.
        total = sum(b.size for b in self.banks)
        if self.updates is not None:
            total += sum(v.size for v in self.updates if v is not None)
        if self.path is not None:
            total += self.path.size
        return total

    def describe(self, name, clock):
        r = self.route
        return dict(
            name=name,
            offset=self.banks[0].offset,
            kept=self.banks[0].length,
            bytes=self.bytes(),
            bill=sum(clock[t] for t in self.stages),
            stages="|".join(self.stages),
            stop=len(self.banks) if r is None else r.stop,
            mode="normal" if r is None else r.mode,
            tail=0 if r is None else r.tail,
        )


def mean_rank(bank, q, limit):
    k, _ = bank.interior()
    m = mx.zeros(k.shape[:2], dtype=mx.float32)
    for x in tile(q, k, limit):
        m = m + mx.softmax(x, axis=-1).sum(axis=1)
        mx.eval(m)
    rank = mx.argsort(-m, axis=1)
    mx.eval(rank)
    return rank


def source_probes(net, states, n, old=None):
    rows = []
    for layer, z in zip(net.layers, states, strict=True):
        q = transport(probes(layer, z), net.args.num_key_value_heads, n, old)
        mx.eval(q)
        rows.append(q)
    return rows


def write_angular(banks, q, ranks, size, options, limit):
    rows = []
    for bank, query, order in zip(banks, q, ranks, strict=True):
        k, _ = bank.interior()
        j = addresses("peak", k, size, order)
        item = synthesize(query, bank, j, options, limit)
        mx.eval(*item.arrays())
        rows.append(item)
    return rows


def flatten(banks, original, q, fold, guard, step):
    flat = []
    updates = []
    for bank, full, query in zip(banks, original, q, strict=True):
        extra = select_guard(full, guard) if fold.method != "drop" else None
        b, c, _ = project(query, bank, extra, fold.method, step if fold.tangent else 0)
        mx.eval(*b.arrays())
        if c is not None:
            mx.eval(c.u, c.v, c.left, c.right)
        flat.append(b)
        updates.append(c)
    return flat, updates if any(c is not None for c in updates) else None


def identical(left, right):
    if len(left) != len(right):
        return False
    for first, second in zip(left, right, strict=True):
        if first.offset != second.offset or first.length != second.length:
            return False
        for a, b in zip(first.arrays(), second.arrays(), strict=True):
            if a.dtype != b.dtype or not mx.array_equal(a, b).item():
                return False
    return True


def construct(net, book, count, menu, chunk=512, limit=128, gap=4, step=0.5, guard=64, dual=True):
    """The document-only writer cannot see a single question. Order dependencies before users."""
    clock = {}
    frames = {}
    queries = {}
    ranks = {}
    paths = {}
    owners = {}

    def pay(name, fun, *args, **kwargs):
        if name in clock or "|" in name:
            raise ValueError("Duplicated or ambiguous charge")
        value, clock[name] = timed(fun, *args, **kwargs)
        return value

    def add(name, frame):
        if not name or name in frames:
            raise ValueError("Duplicated method")
        if frame.route is None:
            validate(frame.banks)
        frames[name] = frame

    need = any(
        (isinstance(t, Write) and t.source in ("future", "old"))
        or (isinstance(t, Route) and t.exit.learned)
        for t in menu
    )
    states = None
    if need:
        if dual:
            standard = pay("write", prefill, net, book.prefix, chunk)
        full, states = pay("record", record, net, book.prefix, count, chunk)
        if dual:
            if not identical(standard, full):
                raise ArithmeticError("Recording changed the prefix")
            del standard
    else:
        full = pay("write", prefill, net, book.prefix, chunk)
    base = "write" if "write" in clock else "record"
    add("full", Frame(full, (base,)))
    native = pay("restore", restore, full)
    add("native", Frame(full, (base, "restore")))
    header = pay("blank", prefill, net, book.prefix[:8], chunk)
    add("blank", Frame(header, ("blank",)))
    small = pay("pack", lambda: list(low_precision(full)))
    add("int4", Frame(small, (base, "pack")))
    n = full[0].offset
    for item in menu:
        if isinstance(item, Write):
            src = item.source
            opt = Fit(item.method, step=0.2 if item.radial else step)
            stages = ["record" if src in ("future", "old") else base]
            if src != "none":
                entry = "probes_" + src
                if src not in queries:
                    if src == "repeat":
                        queries[src] = pay(entry, calibrate, net, full, book.repeat, count, chunk)
                    else:
                        old = sample_positions(n, count) if src == "old" else None
                        queries[src] = pay(entry, source_probes, net, states, n, old)
                stages.append(entry)
            q = queries.get(src)
            key = "rank_" + src + "_" + item.rule
            if item.rule in ("mean", "peak", "keydiff"):
                if key not in ranks:
                    if item.rule == "mean":

                        def averaging(q=q):
                            return [mean_rank(b, v, limit) for b, v in zip(full, q, strict=True)]

                        ranks[key] = pay(key, averaging)
                    else:

                        def ranking(rule=item.rule, q=q):
                            return list(prioritize(full, rule, q, limit))

                        ranks[key] = pay(key, ranking)
                stages.append(key)
            last = "fit_" + item.name
            if item.radial or item.rule not in ("peak", "mean"):

                def choose(item=item, key=key, opt=opt, q=q):
                    return list(compact(full, item.rule, item.size, opt, ranks.get(key), q, limit))

                banks = pay(last, choose)
            else:
                banks = pay(last, write_angular, full, q, ranks[key], item.size, opt, limit)
            add(item.name, Frame(banks, tuple([*stages, last])))
            owners[item.name] = src
        elif isinstance(item, Fold):
            parent = frames[item.parent]
            q = queries[owners[item.parent]]
            name = "project_" + item.name
            banks, updates = pay(name, flatten, parent.banks, full, q, item, guard, step)
            add(item.name, Frame(banks, parent.stages + (name,), updates))
        elif isinstance(item, Route):
            parent = frames[item.parent]
            route = item.exit
            if parent.route is not None or route.stop > len(parent.banks):
                raise ValueError("Invalid nested route or depth")
            stages = list(parent.stages)
            path = None
            if route.learned:
                if "record" not in stages:
                    stages[stages.index(base)] = "record"
                name = f"path_{route.stop}_{route.mode}"
                if name not in paths:
                    paths[name] = pay(
                        name, fit, states, route.stop, gap, route.mode, eps=net.args.rms_norm_eps
                    )
                stages.append(name)
                path = paths[name]
            add(item.name, Frame(parent.banks, tuple(stages), parent.updates, route, path))
        else:
            raise ValueError("Unknown plan")
    info = {name: t.describe(name, clock) for name, t in frames.items()}
    return frames, native, info, clock
