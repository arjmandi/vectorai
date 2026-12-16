"""Give each constrained fit the exact key selection and costs of its matched control."""

from dataclasses import dataclass

import mlx.core as mx

from .bary_fit import Rule, heads
from .folio_data import KEEP_LEFT, KEEP_RIGHT
from .folio_fit import Fit, finish, take
from .match_fit import crop, observe, store_head
from .match_writer import Match, Repack, Writer

PRIMARY = "share_1_1"


@dataclass(frozen=True)
class Bounded(Match):
    """The parent selector is always the raw unweighted matching scheme."""

    fix: str = "flow"
    rule: Rule | None = None

    def __post_init__(self):
        super().__post_init__()
        if (
            self.fix not in ("flow", "equal", "clip", "ridge")
            or self.method != "raw"
            or self.tangent
            or ((self.fix == "flow") != isinstance(self.rule, Rule))
            or (
                self.fix in ("clip", "ridge")
                and (self.source != "repeat" or self.budget != "published")
            )
        ):
            raise ValueError("Check proposal and baseline")


def pilot(size=192):
    if size not in (32, 192):
        raise ValueError("Unknown budget")
    source = ("repeat", size, "published")
    forecast = ("future", size, "energy")
    methods = [
        Match("raw", *source, "raw"),
        Bounded("equal", *source, "raw", fix="equal"),
        Match("published", *source, "reference"),
        Repack("no_pad", "published", 0),
        Repack("one_group", "published", 10**7),
        Repack("back", "published", 128),
        Bounded("clip", *source, "raw", fix="clip"),
        Bounded("ridge", *source, "raw", fix="ridge"),
        Match("relative", *source, "relative"),
        Match("tangent", *source, "slope"),
    ]
    for p in (0, 1, 2):
        for k in (1, 4, 16):
            methods.append(Bounded(f"share_{p}_{k}", *source, "raw", rule=Rule(p, k)))
    for k in (1, 4, 16):
        methods.append(Bounded(f"angular_{k}", *source, "raw", rule=Rule(1, k, True)))
    methods.extend(
        [
            Repack("share_thin", PRIMARY, 0),
            Repack("share_wide", PRIMARY, 10**7),
            Match("future_raw", *forecast, "raw"),
            Match("once", *forecast, "relative"),
            Bounded("future_share", *forecast, "raw", rule=Rule()),
        ]
    )
    return methods


def control(bank, q, order, budget, fix, previous, limit):
    k, v = bank.interior()
    j = order[:, : max(budget)]
    keys = take(k, j)
    values = take(v, j)
    if fix == "clip":
        lo = v.min(axis=1)
        hi = v.max(axis=1)
    if fix == "ridge":
        _, rows = observe(q, k, v, j, False, limit)
    output = []
    for h, size in enumerate(budget):
        current = values[h, :size]
        if fix == "equal":
            z = mx.full((size,), k.shape[1] / size, dtype=mx.float32)
            weight = mx.log(z)
            out = current
        elif fix in ("ridge", "clip"):
            orig = previous[h]
            weight = orig.weight[KEEP_LEFT:-KEEP_RIGHT]
            if fix == "clip":
                out = mx.clip(orig.value[KEEP_LEFT:-KEEP_RIGHT], lo[h], hi[h])
            else:
                w = mx.exp(weight)[None, :, None]
                out = finish(crop(rows, h, size), w, current[None], Fit())[0]
        else:
            raise ValueError("Unknown comparison")
        output.append(store_head(bank, h, keys[h, :size], out, weight))
    mx.eval([(b.key, b.value, b.weight) for b in output])
    return output


def estimate(item, banks, queries, orders, sizes, limit, prior):
    layers = []
    for i, (bank, q, j, counts) in enumerate(zip(banks, queries, orders, sizes, strict=True)):
        if item.fix == "flow":
            part = heads(bank, q, j, counts, item.rule, limit)
        else:
            prev = prior[i] if prior is not None else None
            part = control(bank, q, j, counts, item.fix, prev, limit)
        layers.append(part)
    return layers


class Author(Writer):
    def uneven(self, item):
        if not isinstance(item, Bounded):
            super().uneven(item)
            return
        q, stages = self.probes(item)
        kind = f"rms_{item.source}_0"
        tag = f"allocation_{kind}_{item.budget}_{item.size}"
        if kind not in self.choices or tag not in self.widths:
            raise ValueError("Place matched selection before a new fit")
        orders, _ = self.choices[kind]
        counts = self.widths[tag]
        stages.extend([kind, tag])
        prior = None
        fallbacks = 0
        if item.fix in ("clip", "ridge"):
            prior, _, selected, fallbacks = self.segments["published"]
            if tuple(stages) != selected[:-1] or selected[-1] != "fit_published":
                raise ValueError("Reference support or charges differ")
            stages.append(selected[-1])
        name = "fit_" + item.name
        parts = self.pay(name, estimate, item, self.full, q, orders, counts, self.limit, prior)
        info = (parts, True, (*stages, name), fallbacks)
        if any(isinstance(z, Repack) and z.parent == item.name for z in self.menu):
            self.segments[item.name] = info
        self.rearrange(item, info)
