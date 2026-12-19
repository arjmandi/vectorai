"""Frozen QuALITY development panel. A first training check exercises all alternatives."""

from dataclasses import dataclass

import numpy as np

from .bary_fit import Rule
from .bary_writer import Author, Bounded
from .match_budget import allocation
from .match_menu import chart
from .match_writer import Match, Route, Write
from .spine_read import Exit
from .velocity_window import LIVE

STUDY = "horizon"
OPTIONS = dict(chunk=512, limit=128, dual=True)
SEED = 840527
SCALES = ("low", "once", "high", "wide")
WIDTHS = (96, 192, 384, 768)
ALIASES = ("tile", *(v.name for v in LIVE))
DIRECT = (
    "native",
    "full",
    "tile",
    "int4",
    "blank",
    "stride",
    "trail",
    "keydiff",
    "peak",
    "published",
)


@dataclass(frozen=True)
class Sharing:
    name: str


def roster(short=False):
    k = 32 if short else 192
    common = ("repeat", k, "published")
    forecast = ("future", k, "energy")
    methods = [
        *(Write(name, "none", k, name) for name in ("stride", "trail", "keydiff")),
        Write("peak", "repeat", k),
        Write("response", "future", k, method="response"),
        Write("angle", "future", k, method="slope"),
        Match("raw", *common, "raw"),
        Match("published", *common, "reference"),
        Match("relative", *common, "relative"),
        Match("tangent", *common, "slope"),
        Bounded("share_1_1", *common, "raw", rule=Rule()),
        Bounded("share_1_4", *common, "raw", rule=Rule(1, 4)),
        Match("future_raw", *forecast, "raw"),
        Match("once", *forecast, "relative"),
        Match("once_rate", *forecast, "slope"),
        Bounded("future_share", *forecast, "raw", rule=Rule()),
        Match("low", "future", k // 2, "energy", "relative"),
        Match("high", "future", 2 * k, "energy", "relative"),
        Match("wide", "future", 4 * k, "energy", "relative"),
        *(
            Route("at24_" + kind, "angle", Exit(24, kind))
            for kind in ("early", "two_far", "copy", "slope")
        ),
        *(Sharing(name) for name in ALIASES),
    ]
    if len(chart(methods)) != 32:
        raise ArithmeticError("Incorrect reader count")
    return methods


def nested(energy, capacity, budget):
    if capacity not in (32, 192) or budget not in (
        capacity // 2,
        capacity,
        capacity * 2,
        capacity * 4,
    ):
        raise ValueError("Check levels")
    weights = np.asarray(energy)
    if weights.ndim != 3 or weights.shape[2] < 4 * capacity:
        raise ValueError("Insufficient interior")
    layers, h = weights.shape[:2]
    choices = weights[:, :, : 4 * capacity].reshape(layers * h, -1)
    return (
        np.array(allocation(choices, layers * h * budget, capacity // 4))
        .reshape(layers, h)
        .tolist()
    )


class Written(Author):
    """The additional levels share only the ranked key list and the original probes."""

    def __init__(self, model, book, menu, count, **kw):
        base = [q for q in menu if not isinstance(q, Sharing)]
        self.more = [q.name for q in menu if isinstance(q, Sharing)]
        if tuple(self.more) != ALIASES or [v.name for v in menu[-len(self.more) :]] != self.more:
            raise ValueError("Unexpected additional readouts")
        super().__init__(model, book, base, count, **kw)
        self.capacity = next(m.size for m in base if m.name == "once")

    def uneven(self, item):
        if item.name in ("low", "high", "wide"):
            choice = "rms_future_0"
            tag = f"allocation_{choice}_energy_{item.size}"
            if tag in self.widths or choice not in self.choices:
                raise ValueError("Supply the primary single-pass selection first")
            _, energy = self.choices[choice]
            self.widths[tag] = self.pay(tag, nested, energy, self.capacity, item.size)
        super().uneven(item)

    def construct(self):
        frames, native, info, clock = super().construct()
        for name in self.more:
            # Same stored object and exactly the same setup bill. Construct a new
            # account when the first request arrives, inside the timed call.
            frames[name] = frames["full"]
            info[name] = dict(info["full"], name=name)
        return frames, native, info, clock
