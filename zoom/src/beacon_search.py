"""Choose on the design sample. Deployment receives a fixed rule and observation arrays."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .beacon import COST, require
from .beacon_field import ARMS, PREMIUM, PRICES, buy_count, gap, prefix_buy
from .beacon_panel import result_table

MODES = {
    "subset": ("winner", "subset"),
    "uniform": ("winner", "subset"),
    "source": ("source", "subset"),
    "raw": ("raw", "subset"),
    "greedy": ("winner", "greedy"),
    "direct": ("winner", "direct"),
    "prefix2": ("winner", 2),
    "prefix3": ("winner", 3),
    "prefix5": ("winner", 5),
    "prefix_raw": ("raw", 5),
    "prefix_source": ("source", 5),
    "direct2": ("loss", 2),
    "direct3": ("loss", 3),
    "direct5": ("loss", 5),
}
STATIC = ("retrieval", "locator", "learned")
DIAGNOSTIC = ("gap_retrieval", "gap_locator", "gap_prefix")
RULES = {"target": 0.01, "strict": 0.0, "half": 0.005}
CAPPED = {"at050": 0.5, "at090": 0.9, "at100": 1.0}


@dataclass(frozen=True)
class Setting:
    family: str
    late: int = 0
    hard: int = 0
    step: int = 0
    menu: str = ""
    full: bool = False

    def options(self):
        return tuple(COST.index(int(v)) for v in self.menu)

    def validate(self):
        require(
            type(self.full) is bool
            and type(self.step) is int
            and self.late in PREMIUM
            and self.hard in PREMIUM,
            "Incorrect setting",
        )
        if self.family in MODES:
            fn = MODES[self.family][1]
            require(0 <= self.step < len(PRICES), "Unknown price")
            if self.family == "uniform":
                require(self.late == self.hard == 0, "Nonzero premium")
            if isinstance(fn, int) and not self.full:
                require(len(self.menu) == fn and self.options() in ARMS, "Bad instruction set")
            else:
                require(not self.menu, "Unexpected menu")
        elif self.family in STATIC:
            require(0 <= self.step <= 8 and not self.full, "Bad count")
        elif self.family not in DIAGNOSTIC:
            raise ValueError("Unknown selector")
        return self

    def json(self):
        return asdict(self)


def operator(est, family, late, hard):
    target, kind = MODES[family]
    if target == "loss":
        values = est.direct(late, hard)
    else:
        f = est.field(target, late, hard)
        if isinstance(kind, str):
            return lambda _menu, t: f.buy(t, kind)
        values = f.prefix()
    return lambda menu, t: prefix_buy(values, menu, t)


def serve(setting, y, est):
    """Decide before seeing paid replies, grades or other questions' positions."""
    rule = setting.validate()
    key = rule.family
    if key in STATIC:
        return buy_count(y, est, key, rule.step)
    if key in DIAGNOSTIC:
        loc = key == "gap_locator"
        return gap(y, est, "locator" if loc else "retrieval", key == "gap_prefix")
    if rule.full:
        return np.full(len(est.pointer), 255, dtype=np.int32)
    choose = operator(est, key, rule.late, rule.hard)
    return choose(rule.options(), PRICES[rule.step])


def cells(est, key, prices=PRICES, premiums=PREMIUM):
    _, kind = MODES[key]
    options = [m for m in ARMS if len(m) == kind] if isinstance(kind, int) else [()]
    for a, b in [(0, 0)] if key == "uniform" else product(premiums, repeat=2):
        choose = operator(est, key, a, b)
        for menu in options:
            codes = "".join(str(COST[i]) for i in menu)
            settings = [Setting(key, a, b, PRICES.index(t), codes) for t in prices]
            masks = np.stack([choose(menu, t) for t in prices])
            yield settings, masks
    yield [Setting(key, full=True)], np.full((1, len(est.pointer)), 255, dtype=np.int32)


def grid(ledger, est, key, prices=PRICES, premiums=PREMIUM):
    for settings, masks in cells(est, key, prices, premiums):
        out = result_table(ledger, masks)
        for r, v in enumerate(settings):
            yield dict(
                **v.json(),
                price=PRICES[v.step],
                **{k: float(values[r]) for k, values in out.items()},
            )


def as_rule(row):
    return Setting(**{k: row[k] for k in Setting.__dataclass_fields__}).validate()


def leaders(rows):
    require(len(rows) > 0 and len({r["family"] for r in rows}) == 1, "Mixing families")
    for tag, epsilon in RULES.items():
        valid = [x for x in rows if x["worst"] >= -epsilon]
        if valid:
            best = min(valid, key=lambda x: (x["reads"], -x["worst"]))
        else:
            best = min(rows, key=lambda x: (-x["worst"], x["reads"]))
        yield dict(tag=tag, met=int(bool(valid)), **best)
    for tag, cap in CAPPED.items():
        valid = [x for x in rows if x["reads"] <= cap]
        if valid:
            best = min(valid, key=lambda x: (-x["f1"], -x["worst"]))
        else:
            best = min(rows, key=lambda x: (x["reads"], -x["f1"]))
        yield dict(tag=tag, met=int(bool(valid)), **best)


def controls():
    return [Setting(key, step=k) for key in STATIC for k in range(9)] + [
        Setting(key) for key in DIAGNOSTIC
    ]


def plan(rows):
    pairs = [(r["tag"], as_rule(r)) for r in rows]
    require(
        len(pairs) == len(MODES) * (len(RULES) + len(CAPPED))
        and {(tag, s.family) for tag, s in pairs} == set(product((*RULES, *CAPPED), MODES)),
        "Incomplete selected family",
    )
    return pairs
