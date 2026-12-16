"""Two service decisions. The first takes only forecasts. The second sees at most one reply."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .beacon import require
from .beacon_field import POWERS, PREMIUM, PRICES, SIZE
from .beacon_search import CAPPED, RULES, leaders
from .lantern import ESTIMATES, channel, deliver
from .native import extension

# suffix, resolution, permitted first choices, conditional frequency table, premiums
VARIANTS = [
    ("fine", 15, 0, False, True),
    ("score", 5, 0, False, True),
    ("span", 3, 0, False, True),
    ("bit", 2, 0, False, True),
    ("blank", 1, 0, False, True),
    ("top", 15, 1, False, True),
    ("force", 15, 2, False, True),
    ("rate", 15, 0, True, True),
    ("plain", 15, 0, False, False),
]
FAMILIES = {
    f"{target}_{suffix}": (target, h, m, constant, premiums)
    for target in ESTIMATES
    for suffix, h, m, constant, premiums in VARIANTS
}
LIMITS = {target + "_stop": target for target in ESTIMATES}
FAMILIES_ALL = (*FAMILIES, *LIMITS)
CUTS = tuple(np.arange(-16, 97, dtype=float) * 0.25)


@dataclass(frozen=True)
class Setting:
    family: str
    late: int = 0
    hard: int = 0
    step: int = 0
    full: bool = False

    def checked(self):
        require(
            type(self.full) is bool
            and type(self.step) is int
            and self.family in FAMILIES_ALL
            and all(type(v) is int and v in PREMIUM for v in (self.late, self.hard)),
            "Invalid two-stage choice",
        )
        if self.full:
            require(self.step == self.late == self.hard == 0, "Invalid exhaustive override")
        elif self.family in LIMITS:
            require(self.late == self.hard == 0 and 0 <= self.step < len(CUTS), "Wrong stop choice")
        else:
            require(
                0 <= self.step < len(PRICES)
                and (FAMILIES[self.family][4] or self.late == self.hard == 0),
                "Unknown policy",
            )
        return self

    def price(self):
        return None if self.full or self.family in LIMITS else PRICES[self.step]

    def cutoff(self):
        return CUTS[self.step] if self.family in LIMITS and not self.full else None

    def json(self):
        return asdict(self)


def labels(selected):
    require(
        len(selected) == len(FAMILIES_ALL) * (len(RULES) + len(CAPPED))
        and set((v["family"], v["tag"]) for v in selected)
        == set(product(FAMILIES_ALL, (*RULES, *CAPPED))),
        "Incomplete collection",
    )
    return [
        (v["tag"], Setting(**{k: v[k] for k in Setting.__dataclass_fields__}).checked())
        for v in selected
    ]


def configurations(key, premiums=PREMIUM, prices=PRICES):
    if key in LIMITS:
        yield [Setting(key, step=j) for j in range(len(CUTS))]
    else:
        for late, hard in product(premiums, repeat=2) if FAMILIES[key][4] else [(0, 0)]:
            yield [Setting(key, late, hard, PRICES.index(x)) for x in prices]
    yield [Setting(key, full=True)]


def responses(model, y):
    # All conditional distributions are prepared from the visible arrays first.
    return {
        (key, constant): model.predict(y, key, constant)
        for key in ("winner", "source")
        for constant in (False, True)
    }


def prediction(est, tables, family):
    key, h, _, constant, _ = FAMILIES[family]
    return channel(est, key, tables["source" if key == "source" else "winner", constant], h)


def calculate(law, field, prices, mode=0):
    require(
        law.prior.shape == field.weights.shape and type(mode) is int and mode in (0, 1, 2),
        "Invalid experiment",
    )
    return extension("lantern").calculate(
        law.prior, field.weights, field.fallback, law.yes, law.no, np.asarray(prices, float), mode
    )


@dataclass(frozen=True)
class Purchases:
    mask: np.ndarray
    first: np.ndarray
    more: np.ndarray
    value: np.ndarray | None = None
    site: np.ndarray | None = None
    signal: np.ndarray | None = None
    plan: np.ndarray | None = None

    def verify(self):
        require(
            self.mask.dtype == np.uint8
            and self.mask.shape == self.first.shape == self.more.shape
            and np.min(self.first) >= 0
            and np.min(self.more) >= 0
            and np.array_equal(self.first + self.more, SIZE[self.mask]),
            "Unpaid or repeated reply",
        )
        if self.site is not None:
            require(
                self.site.shape == self.mask.shape
                and self.site.max() <= 8
                and np.array_equal(self.first, (self.site < 8).astype(int))
                and self.signal is not None,
                "Wrong first position",
            )
        return self


def single_batch(mask, value=None):
    bits = mask.astype(np.uint8)
    return Purchases(bits, SIZE[bits], np.zeros_like(bits), value).verify()


def two_batches(y, value, first, plan, callback):
    mask, event = deliver(y, first, plan, callback)
    begin = (first < 8).astype(int)
    return Purchases(mask, begin, SIZE[mask] - begin, value, first, event, plan).verify()


def stop(leading, cutoff, callback):
    reply = callback(np.arange(len(leading)), leading)
    require(reply.shape == (len(leading), 7) and np.isfinite(reply).all(), "Wrong paid information")
    confident = reply[:, 2] - 0.5 * reply[:, 3] >= cutoff
    mask = np.where(confident, POWERS[leading], 255).astype(np.uint8)
    return Purchases(
        mask, np.ones(len(mask), int), SIZE[mask] - 1, None, leading, confident
    ).verify()


def assemble(est, group, law):
    """Make every possible response branch before receiving any observations."""
    s = group[0]
    target, _, mode, _, _ = FAMILIES[s.family]
    field = est.field(target, s.late, s.hard)
    return calculate(law, field, [g.price() for g in group], mode)


def serve(y, est, tables, setting, read, law=None):
    """A single deployed policy. Only the read callback can supply a paid observation."""
    s = setting.checked()
    n = len(est.pointer)
    if s.full:
        return single_batch(np.full(n, 255, np.uint8))
    if s.family in LIMITS:
        leader = getattr(est, LIMITS[s.family]).argmax(1)
        return stop(leader, s.cutoff(), read)
    target, h, _, _, _ = FAMILIES[s.family]
    if h == 1:
        f = est.field(target, s.late, s.hard)
        mask = f.buy(s.price())
        return single_batch(mask, f.value(mask, s.price()))
    if law is None:
        law = prediction(est, tables, s.family)
    values, first, plan = assemble(est, [s], law)
    return two_batches(y, values[0], first[0], plan[0], read)


def select(rows):
    for key in FAMILIES_ALL:
        yield from leaders([v for v in rows if v["family"] == key])
