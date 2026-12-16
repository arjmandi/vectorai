"""Adaptive purchase at a frozen threshold and the matching design search."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .beacon_field import POWERS, PRICES, SIZE
from .beacon_panel import result_table
from .beacon_search import CAPPED, RULES, leaders
from .fusion import Decision
from .fusion_policy import STATS, all_values
from .snell import require, tails
from .snell_data import NAMES, PREMIUM, SPLIT, bound
from .trail import Access, verify_trace

FORMS = ("single", "paid", "split")
ALL = {f"{k}_{form}": (k, form) for k in NAMES for form in (FORMS if k in SPLIT else ("single",))}
TAGS = (*RULES, *CAPPED, "safe100")
PRIMARY = "option_protect_single_target"


@dataclass(frozen=True)
class Policy:
    family: str
    level: int = 0
    start: int = 0
    price: int = 0
    fixed: int = -1

    def check(self):
        require(
            self.family in ALL
            and type(self.level) is int
            and self.level in range(len(PREMIUM))
            and type(self.price) is int
            and self.price in range(len(PRICES))
            and type(self.start) is int
            and -1 <= self.start < len(PRICES)
            and type(self.fixed) is int
            and self.fixed in (-1, 0, 8),
            "Malformed policy",
        )
        if self.fixed != -1:
            require(self.start == self.price == self.level == 0, "Bad fallback")
        else:
            form = ALL[self.family][1]
            require(
                (self.start == -1) == (form == "paid")
                and (form != "single" or self.start == self.price),
                "Inconsistent prices",
            )
        return self

    def model(self):
        return ALL[self.family][0], self.level

    def fee(self, k):
        if k:
            return PRICES[self.price]
        return -1.0 if self.start == -1 else PRICES[self.start]


def labels(values):
    require(
        len(values) == len(ALL) * len(TAGS)
        and {(v["family"], v["tag"]) for v in values} == set(product(ALL, TAGS)),
        "Wrong settings",
    )
    return {
        v["family"] + "_" + v["tag"]: Policy(
            **{k: v[k] for k in Policy.__dataclass_fields__}
        ).check()
        for v in values
    }


def offline(x, models, key):
    prices = np.column_stack([layer(data) for layer, data in zip(models[key], x, strict=True)])
    require(
        prices.shape == (len(x[0]), 8) and np.min(prices) >= 0 and np.max(prices) <= bound(key[1]),
        "Invalid price prediction",
    )
    return prices


def select(view, z, g):
    g.check()
    if g.fixed != -1:
        return view.mask[:, g.fixed]
    bought = np.sum(tails(z[:, 1:]) > g.fee(1), axis=1)
    return view.mask[view.rows, np.where(z[:, 0] > g.fee(0), bought + 1, 0)]


def live(view, reader, models, g):
    g.check()
    active = view.rows
    n = view.n
    history = np.full((n, 8, 7), np.nan)
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    billed = np.zeros(n)
    attempts = 0
    for k in range(8):
        if not len(active) or g.fixed == 0:
            break
        if g.fixed < 0 and g.fee(k) >= 0:
            inputs = view.at(active, history[active, :k])
            forecast = models[g.model()][k](inputs)
            attempts += len(active)
            active = active[forecast > g.fee(k)]
        if not len(active):
            break
        j = view.rank[active, k]
        answer = reader(active, j)
        require(
            answer.shape == (len(active), 7)
            and np.isfinite(answer).all()
            and np.array_equal(answer[:, 6], view.fees[active, j]),
            "Unpaid or incomplete answer",
        )
        history[active, k] = answer
        mask[active] |= POWERS[j].astype(np.uint8)
        trace[active] |= (j.astype(np.uint32) + 1) << (4 * k)
        billed[active] += answer[:, 6]
    index = verify_trace(trace, mask)
    require(
        np.array_equal(index, np.where(np.arange(8) < SIZE[mask, None], view.rank, -1)),
        "Changed inspection order",
    )
    return Decision(mask, trace, billed), attempts


def execute(view, raw, models, g):
    gate = Access(raw)
    act, n = live(view, gate, models, g)
    gate.match(act)
    return act, n


def grid(view, ledger, name, level, z, prices=PRICES):
    steps = [PRICES.index(x) for x in prices]
    remaining = tails(z[:, 1:])
    count = 1 + (remaining[None] > np.asarray(prices)[:, None, None]).sum(2)
    purchases = view.mask[view.rows, count]
    stats = all_values(ledger, z[:, 0], purchases, prices)
    for j, k in enumerate(steps):
        for i, first in enumerate((-1, *steps)):
            if name not in SPLIT and first != k:
                continue
            outcomes = {key: float(v[j, i]) for key, v in stats.items()}
            for form in FORMS if name in SPLIT else ("single",):
                if (
                    form == "single"
                    and first != k
                    or form == "paid"
                    and first != -1
                    or form == "split"
                    and first == -1
                ):
                    continue
                g = Policy(name + "_" + form, level, first, k)
                yield dict(**asdict(g), **outcomes)


def fallback(view, ledger, name):
    for form in FORMS if name in SPLIT else ("single",):
        for depth in (0, 8):
            g = Policy(name + "_" + form, fixed=depth)
            stats = result_table(ledger, view.mask[None, :, depth])
            yield dict(**asdict(g), **{key: float(stats[key][0]) for key in (*STATS, "worst")})


def choose(rows, name):
    for form in FORMS if name in SPLIT else ("single",):
        group = [q for q in rows if q["family"] == name + "_" + form]
        yield from leaders(group)
        valid = [x for x in group if x["reads"] <= 1]
        z = max(valid, key=lambda x: (x["worst"], x["f1"], -x["reads"]))
        yield dict(tag="safe100", met=1, **z)


def verify(view, raw, ledger, models, selected):
    rules = labels(selected)
    for g, v in zip(rules.values(), selected, strict=True):
        act, _ = execute(view, raw, models, g)
        require(np.array_equal(act.billed, ledger.choose(act.mask)["tokens"]), "Bad design bill")
        scores = result_table(ledger, act.mask[None])
        require(
            all(abs(scores[k][0] - v[k]) < 1e-10 for k in (*STATS, "worst")),
            "Different design outcomes",
        )
