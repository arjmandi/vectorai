"""A common authoring pass for equal / unequal heads and the competing question readers."""

from dataclasses import dataclass

import numpy as np

from .folio_build import timed
from .folio_cache import compact, low_precision, prioritize, validate
from .folio_fit import Fit
from .folio_reader import calibrate, prefill, restore, sample_positions
from .match_budget import allocation, public_budget
from .match_fit import choose, fit_heads, scores
from .match_pack import Ragged, pack
from .spine_state import fit, record
from .spine_writer import (
    Fold,
    Frame,
    Route,
    Write,
    flatten,
    identical,
    mean_rank,
    source_probes,
    write_angular,
)


@dataclass(frozen=True)
class Match:
    name: str
    source: str
    size: int
    budget: str
    method: str
    fee: int = 128
    tangent: bool = False

    def __post_init__(self):
        if (
            not self.name
            or self.source not in ("future", "repeat", "old")
            or self.size < 4
            or self.budget not in ("published", "uniform", "energy")
            or self.method not in ("raw", "relative", "slope", "reference")
            or self.fee < 0
        ):
            raise ValueError("Check matched basis")


@dataclass(frozen=True)
class Repack:
    name: str
    parent: str
    fee: int

    def __post_init__(self):
        if not self.name or self.fee < 0 or not self.parent:
            raise ValueError("Invalid alternative grouping")


def discover(banks, queries, limit, h, cap):
    orders = []
    parts = []
    for bank, q in zip(banks, queries, strict=True):
        k, _ = bank.interior()
        order, values = choose(scores(q, k, limit, h), cap)
        orders.append(order)
        parts.append(values)
    return orders, np.stack(parts)


def apportion(budget, size, energies):
    layers, heads, cap = energies.shape
    if budget == "published":
        if (layers, heads) != (36, 8):
            raise ValueError("Qwen3-4B allocation needs 36 layers and eight heads")
        count = public_budget(size)
    elif budget == "uniform":
        count = np.full((layers, heads), size, dtype=int)
    elif budget == "energy":
        x = energies[:, :, : min(4 * size, cap)].reshape(layers * heads, -1)
        count = np.array(allocation(x, layers * heads * size, size // 4)).reshape(layers, heads)
    else:
        raise ValueError("Missing schedule")
    if min(count.flat) < 1 or max(count.flat) > cap or count.sum() != layers * heads * size:
        raise ValueError("Invalid schedule for these inputs")
    return count.tolist()


def estimate(full, queries, orders, counts, method, seed, limit, step):
    heads = []
    failures = 0
    for i, (bank, q, j, sizes) in enumerate(zip(full, queries, orders, counts, strict=True)):
        local, n = fit_heads(bank, q, j, sizes, method, seed + 512 * i, limit, step)
        heads.append(local)
        failures += n
    return heads, failures


def arrays(frame):
    banks = frame.banks
    group = banks[0]
    if isinstance(group, Ragged):
        slots = sum(b.slots for b in banks)
        useful = sum(b.useful for b in banks)
        heads = sum(len(b.sizes) for b in banks)
        groups = [len(b.groups) for b in banks]
    else:
        heads = sum(b.arrays()[0].shape[0] for b in banks)
        slots = useful = sum(b.length * b.arrays()[0].shape[0] for b in banks)
        groups = [1] * len(banks)
    return dict(kept=useful / heads, heads=heads, slots=slots, useful=useful, groups=sum(groups))


class Writer:
    """Each paid stage is named and charged exactly once per stand-alone deployment."""

    def __init__(
        self,
        model,
        book,
        menu,
        count,
        chunk=512,
        limit=128,
        gap=4,
        step=0.5,
        guard=64,
        dual=True,
        seed=431250,
    ):
        self.model = model
        self.n = len(book.prefix)
        self.book = book
        self.menu = menu
        self.count = count
        self.chunk = chunk
        self.limit = limit
        self.gap = gap
        self.step = step
        self.guard = guard
        self.dual = dual
        self.seed = seed
        self.clock = {}
        self.frames = {}
        self.info = {}
        self.queries = {}
        self.choices = {}
        self.sources = {}
        self.states = None
        self.paths = {}
        self.widths = {}
        self.segments = {}

    def pay(self, tag, fun, *args, **kwargs):
        if tag in self.clock or "|" in tag:
            raise ValueError("Repeated or ambiguous writer charge")
        result, self.clock[tag] = timed(fun, *args, **kwargs)
        return result

    def add(self, name, frame, failures=0):
        if not name or name in self.frames:
            raise ValueError("Duplicated method")
        if frame.route is None:
            if isinstance(frame.banks[0], Ragged):
                for b in frame.banks:
                    b.verify()
            else:
                validate(frame.banks)
        self.frames[name] = frame
        t = frame.describe(name, self.clock)
        t.update(arrays(frame))
        t.update(fallbacks=failures)
        self.info[name] = t

    def initialize(self):
        need = any(
            (isinstance(z, (Match, Write)) and z.source in ("future", "old"))
            or (isinstance(z, Route) and z.exit.learned)
            for z in self.menu
        )
        if self.dual or not need:
            full = self.pay("write", prefill, self.model, self.book.prefix, self.chunk)
        if need:
            recorded, self.states = self.pay(
                "record", record, self.model, self.book.prefix, self.count, self.chunk
            )
            if self.dual and not identical(full, recorded):
                raise ArithmeticError("State sampling changed the full prefix")
            full = recorded
        self.base = "write" if "write" in self.clock else "record"
        self.full = full
        self.add("full", Frame(full, (self.base,)))
        self.native = self.pay("restore", restore, full)
        self.add("native", Frame(full, (self.base, "restore")))
        self.add(
            "blank",
            Frame(
                self.pay("blank", prefill, self.model, self.book.prefix[:8], self.chunk), ("blank",)
            ),
        )
        self.add(
            "int4", Frame(self.pay("pack", lambda: list(low_precision(full))), (self.base, "pack"))
        )

    def probes(self, item):
        src = item.source
        self.sources[item.name] = src
        stages = ["record" if src in ("future", "old") else self.base]
        if src == "none":
            return None, stages
        tag = "probes_" + src
        if src not in self.queries:
            if src == "repeat":
                self.queries[src] = self.pay(
                    tag, calibrate, self.model, self.full, self.book.repeat, self.count, self.chunk
                )
            else:
                pos = sample_positions(self.n, self.count) if src == "old" else None
                self.queries[src] = self.pay(
                    tag, source_probes, self.model, self.states, self.n, pos
                )
        return self.queries[src], [*stages, tag]

    def equal(self, item):
        q, stages = self.probes(item)
        key = "rank_" + item.source + "_" + item.rule
        if item.rule in ("peak", "mean", "keydiff"):
            if key not in self.choices:
                if item.rule == "mean":
                    self.choices[key] = self.pay(
                        key,
                        lambda: [
                            mean_rank(b, v, self.limit) for b, v in zip(self.full, q, strict=True)
                        ],
                    )
                else:
                    self.choices[key] = self.pay(
                        key, lambda: list(prioritize(self.full, item.rule, q, self.limit))
                    )
            stages.append(key)
        j = self.choices.get(key)
        opt = Fit(item.method, step=0.2 if item.radial else self.step)
        end = "fit_" + item.name
        if item.radial or item.rule not in ("peak", "mean"):
            output = self.pay(
                end, lambda: list(compact(self.full, item.rule, item.size, opt, j, q, self.limit))
            )
        else:
            output = self.pay(end, write_angular, self.full, q, j, item.size, opt, self.limit)
        self.add(item.name, Frame(output, (*stages, end)))

    def uneven(self, item):
        q, stages = self.probes(item)
        # A published proportion can assign more than four times the average.
        cap = self.full[0].interior()[0].shape[1]
        kind = f"rms_{item.source}_{int(item.tangent)}"
        if kind not in self.choices:
            self.choices[kind] = self.pay(
                kind, discover, self.full, q, self.limit, self.step if item.tangent else 0.0, cap
            )
        orders, energy = self.choices[kind]
        tag = f"allocation_{kind}_{item.budget}_{item.size}"
        if tag not in self.widths:
            self.widths[tag] = self.pay(tag, apportion, item.budget, item.size, energy)
        counts = self.widths[tag]
        name = "fit_" + item.name
        parts, fallbacks = self.pay(
            name,
            estimate,
            self.full,
            q,
            orders,
            counts,
            item.method,
            self.seed,
            self.limit,
            self.step,
        )
        stages.extend([kind, tag, name])
        info = (parts, item.method != "raw", tuple(stages), fallbacks)
        if any(isinstance(z, Repack) and z.parent == item.name for z in self.menu):
            self.segments[item.name] = info
        self.rearrange(item, info)

    def rearrange(self, item, info):
        parts, weighted, stages, fallbacks = info
        name = "group_" + item.name
        banks = self.pay(name, lambda: [pack(self.n, r, item.fee, weighted) for r in parts])
        self.add(item.name, Frame(banks, (*stages, name)), fallbacks)

    def continue_with(self, item):
        parent = self.frames[item.parent]
        r = item.exit
        if parent.route is not None or r.stop > len(parent.banks):
            raise ValueError("Invalid nested route or depth")
        stages = list(parent.stages)
        path = None
        if r.learned:
            if "record" not in stages:
                stages[stages.index(self.base)] = "record"
            name = f"path_{r.stop}_{r.mode}"
            if name not in self.paths:
                self.paths[name] = self.pay(
                    name,
                    fit,
                    self.states,
                    r.stop,
                    self.gap,
                    r.mode,
                    eps=self.model.args.rms_norm_eps,
                )
            stages.append(name)
            path = self.paths[name]
        self.add(
            item.name,
            Frame(parent.banks, tuple(stages), parent.updates, r, path),
            self.info[item.parent]["fallbacks"],
        )

    def construct(self):
        self.initialize()
        for item in self.menu:
            if isinstance(item, Write):
                self.equal(item)
            elif isinstance(item, Fold):
                parent = self.frames[item.parent]
                q = self.queries[self.sources[item.parent]]
                name = "project_" + item.name
                banks, updates = self.pay(
                    name, flatten, parent.banks, self.full, q, item, self.guard, self.step
                )
                self.add(item.name, Frame(banks, parent.stages + (name,), updates))
            elif isinstance(item, Match):
                self.uneven(item)
            elif isinstance(item, Repack):
                self.rearrange(item, self.segments[item.parent])
            elif isinstance(item, Route):
                self.continue_with(item)
            else:
                raise ValueError("Unknown algorithm")
        return self.frames, self.native, self.info, self.clock
