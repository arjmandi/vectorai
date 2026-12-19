"""Fixed-price and designed clock policies, with age-independent deployment receipts."""

from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from .beacon import require
from .beacon_field import PREMIUM, PRICES
from .beacon_search import CAPPED, RULES, leaders
from .chime import EXACT, MODES, live, solve
from .chime_fit import LEVELS, NAMES
from .prism_trial import SETTING
from .trail import Access
from .trail_policy import metrics

FAMILIES = {
    f"{key}_{kind}" + ("_paid" if force else ""): (key, mode, force)
    for (key, (kind, mode), force) in product(NAMES, MODES.items(), (False, True))
}

SELECT = {k: v for k, v in FAMILIES.items() if v[1] != EXACT}
PRIMARY = "fixed_winner_full_direct"


@dataclass(frozen=True)
class Rule:
    family: str
    late: int = 0
    hard: int = 0
    step: int = 0
    full: bool = False
    level: str = "direct"

    def checked(self):
        require(
            self.family in FAMILIES
            and self.level in LEVELS
            and all(type(v) is int and v in PREMIUM for v in (self.late, self.hard))
            and type(self.step) is int
            and 0 <= self.step < len(PRICES)
            and type(self.full) is bool
            and (not self.full or self.step == self.late == self.hard == 0),
            "Wrong clock choice",
        )
        return self

    def price(self):
        return PRICES[self.step]

    def transfer(self):
        require("_weight" in self.family, "Only benefit order can transfer")
        return replace(self, family=self.family.replace("_weight", "_full")).checked()


def labels(selected):
    need = set(product(SELECT, (*RULES, *CAPPED)))
    require(
        len(selected) == len(need) and {(v["family"], v["tag"]) for v in selected} == need,
        "Missing selected policies",
    )
    return [
        (v["tag"], Rule(**{k: v[k] for k in Rule.__dataclass_fields__}).checked()) for v in selected
    ]


def configurations(selected):
    jobs = {}
    for family, (name, _, _) in FAMILIES.items():
        price, a, b = SETTING[name]
        for level in LEVELS:
            jobs["fixed_" + family + "_" + level] = Rule(
                family, a, b, PRICES.index(price), level=level
            ).checked()
    for tag, rule in labels(selected):
        jobs[rule.family + "_" + tag] = rule
        if "_weight" in rule.family:
            alt = rule.transfer()
            jobs[alt.family + "_" + tag] = alt
    require(len(jobs) == 160 and PRIMARY in jobs, "Wrong policy inventory")
    return jobs


def assess(ledger, rules, masks, lines):
    scores = metrics(ledger, masks)
    for j, g in enumerate(rules):
        if g.full:
            scores["rounds"][j] = 1
        yield dict(
            **asdict(g),
            price=g.price(),
            lines=float(lines[j].mean()),
            **{k: float(v[j]) for k, v in scores.items()},
        )


def grid(est, times, ledger, family, prices=PRICES, premiums=PREMIUM):
    key, mode, force = SELECT[family]
    prior = getattr(est, key)
    for late, hard in product(premiums, repeat=2):
        f = est.field(key, late, hard)
        result = solve(prior, f, prices, mode, force, replay=times[key])
        rules = [Rule(family, late, hard, PRICES.index(p)).checked() for p in prices]
        yield from assess(ledger, rules, result.mask, result.lines)
    masks = np.full((1, ledger.n), 255, np.uint8)
    yield from assess(ledger, [Rule(family, full=True)], masks, np.zeros_like(masks))


def reader(est, view, raw, rule):
    name, mode, force = FAMILIES[rule.checked().family]
    if rule.full:
        return np.full(len(est.pointer), 255, np.uint8), None
    gate = Access(raw)
    action = live(
        getattr(est, name),
        est.field(name, rule.late, rule.hard),
        rule.price(),
        mode,
        force,
        gate,
        lambda i, j, x: view.clock(name, rule.level, i, j, x),
    )
    gate.match(action)
    return action.mask, action


def verify(est, view, raw, times, ledger, selected):
    for (tag, rule), row in zip(labels(selected), selected, strict=True):
        name, mode, force = FAMILIES[rule.family]
        mask, action = reader(est, view, raw, rule)
        if rule.full:
            lines = np.zeros((1, len(mask)))
        else:
            repeated = solve(
                getattr(est, name),
                est.field(name, rule.late, rule.hard),
                [rule.price()],
                mode,
                force,
                replay=times[name],
            )
            require(np.array_equal(action.trace, repeated.trace[0]), "Different purchased sequence")
            require(np.array_equal(action.billed, ledger.choose(mask)["tokens"]), "Bad bill")
            lines = repeated.lines
        summary = next(assess(ledger, [rule], mask[None], lines))
        require(tag == row["tag"], "Unexpected tag")
        for key, z in summary.items():
            require(
                abs(row[key] - z) < 1e-10 if type(z) is float else z == row[key],
                "Decision changed " + key,
            )


def choose(rows):
    return list(leaders(rows))
