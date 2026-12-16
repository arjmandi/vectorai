"""Document-only construction. No question string, length, label or identifier is an input."""

from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx

from .folio_cache import compact, low_precision, prioritize, validate
from .folio_fit import Fit
from .folio_reader import calibrate, prefill, restore


@dataclass(frozen=True)
class Recipe:
    name: str
    rule: str
    size: int
    fit: Fit = Fit("raw")

    def __post_init__(self):
        if (
            self.rule not in ("peak", "stride", "trail", "keydiff")
            or not self.name
            or self.size < 1
        ):
            raise ValueError("Check recipe")
        if self.rule != "peak" and self.fit.method != "raw":
            raise ValueError("Only fit the shared selection")


def timed(function, *args, **kwargs):
    mx.synchronize()
    start = perf_counter()
    x = function(*args, **kwargs)
    mx.synchronize()
    return x, perf_counter() - start


def construct(net, document, count, recipes, chunk=512, tile=128):
    if not recipes or len(set(r.name for r in recipes)) != len(recipes):
        raise ValueError("Specify a non-empty, distinct menu")
    mem = {}
    fees = {}
    meta = {}

    def add(name, banks, *parts):
        if name in mem:
            raise ValueError("Name in use")
        validate(banks)
        mem[name] = banks
        meta[name] = dict(
            name=name,
            offset=banks[0].offset,
            kept=banks[0].length,
            bytes=sum(b.size for b in banks),
            bill=sum(fees[k] for k in parts),
            stages="|".join(parts),
        )

    original, fees["write"] = timed(prefill, net, document.prefix, chunk)
    add("full", original, "write")
    native, fees["native"] = timed(restore, original)
    add("native", original, "write", "native")
    blank, fees["blank"] = timed(prefill, net, document.prefix[:8], chunk)
    add("blank", blank, "blank")
    low, fees["pack"] = timed(lambda: list(low_precision(original)))
    add("int4", low, "write", "pack")
    queries, fees["probes"] = timed(calibrate, net, original, document.repeat, count, chunk)
    orders = {}
    for rule in ("keydiff", "peak"):
        orders[rule], fees[rule] = timed(
            lambda rank=rule: list(prioritize(original, rank, queries, tile))
        )

    def synthesize(item):
        return list(
            compact(original, item.rule, item.size, item.fit, orders.get(item.rule), queries, tile)
        )

    for item in recipes:
        parts = ["write"]
        if item.rule == "peak":
            parts += ["probes", "peak"]
        if item.rule == "keydiff":
            parts.append("keydiff")
        key = "fit_" + item.name
        bank, fees[key] = timed(synthesize, item)
        add(item.name, bank, *parts, key)
    return mem, native, meta, fees
