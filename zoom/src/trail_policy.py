"""Choose the controller on development data. Oracle disclosures use a separate interface."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .beacon import require, strength
from .beacon_field import PREMIUM, PRICES, SIZE
from .beacon_panel import result_table
from .beacon_search import CAPPED, RULES
from .lantern import CELL, categories, channel
from .trail import ALWAYS, EXACT, IMMEDIATE, PERFECT, PRIOR, WEIGHT, Access, sequential, solve

NAMES = ("winner", "source")
PROCEDURES = [
    ("exact", EXACT, 2, False),
    ("paid", EXACT, 2, True),
    ("rank", PRIOR, 2, False),
    ("weight", WEIGHT, 2, False),
    ("first", PRIOR, 2, True),
    *((f"now{h}", IMMEDIATE, h, False) for h in (2, 5, 15)),
    *((f"start{h}", ALWAYS, h, True) for h in (2, 5, 15)),
    ("oracle", PERFECT, 2, False),
]
FAMILIES = {
    f"{k}_{label}": (k, mode, h, mandatory)
    for k in NAMES
    for label, mode, h, mandatory in PROCEDURES
}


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
            and self.family in FAMILIES
            and 0 <= self.step < len(PRICES)
            and all(type(t) is int and t in PREMIUM for t in (self.late, self.hard))
            and (not self.full or self.step == self.late == self.hard == 0),
            "Invalid rule",
        )
        return self

    def price(self):
        return PRICES[self.step]

    @property
    def ideal(self):
        return FAMILIES[self.family][1] == PERFECT

    def json(self):
        return asdict(self)


def labels(selected):
    need = set(product(FAMILIES, (*RULES, *CAPPED)))
    require(
        len(selected) == len(need) and {(v["family"], v["tag"]) for v in selected} == need,
        "Missing policies",
    )
    return [
        (v["tag"], Setting(**{k: v[k] for k in Setting.__dataclass_fields__}).checked())
        for v in selected
    ]


def laws(est, predictor, y):
    output = {}
    for name in NAMES:
        origin = channel(est, name, predictor.predict(y, name))
        for h in (2, 5, 15):
            output[name, h] = origin if h == 15 else origin.reduce(h)
    return output


def metrics(ledger, decisions):
    output = result_table(ledger, decisions)
    i = np.arange(ledger.n)
    output["grounded"] = (ledger.source[i, decisions] * ledger.f1[i, decisions]).mean(1)
    output["rounds"] = output["reads"].copy()
    output["skip"] = (decisions == 0).mean(1)
    output["repeat"] = (SIZE[decisions] > 1).mean(1)
    return output


def evaluation(ledger, rules, masks, visited, single=False):
    stats = metrics(ledger, masks)
    if single:
        stats["rounds"][:] = 1.0
    for j, g in enumerate(rules):
        yield dict(
            **g.json(),
            price=g.price(),
            ideal=int(g.ideal),
            visits=float(np.mean(visited[j])),
            maximum=int(np.max(visited[j])),
            **{k: float(v[j]) for k, v in stats.items()},
        )


def signals(y, raw, source):
    response = categories(y, raw)
    return {
        2: CELL[2][response].astype(np.uint8),
        5: CELL[5][response].astype(np.uint8),
        15: response.astype(np.uint8),
        "winner": (np.arange(8) == strength(y, raw).argmax(1)[:, None]).astype(np.uint8),
        "source": source.astype(np.uint8),
    }


def grid(est, models, ledger, outcomes, family, prices=PRICES, premiums=PREMIUM):
    name, mode, h, force = FAMILIES[family]
    events = outcomes[name if mode == PERFECT else h]
    law = models[name, h]
    for a, b in product(premiums, repeat=2):
        field = est.field(name, a, b)
        plan = solve(law, field, prices, mode, force, observations=events)
        settings = [Setting(family, a, b, PRICES.index(price)).checked() for price in prices]
        yield from evaluation(ledger, settings, plan.mask, plan.visits)
    masks = np.full((1, ledger.n), 255, np.uint8)
    yield from evaluation(ledger, [Setting(family, full=True)], masks, np.zeros_like(masks), True)


def execute(y, raw, est, models, rule, privileged=None):
    """No label can enter a non-oracle policy. Recompute decisions without the design replay."""
    rule.checked()
    require(rule.ideal == (privileged is not None), "Disclosure violation")
    if rule.full:
        return np.full(len(est.pointer), 255, np.uint8), None
    name, mode, h, force = FAMILIES[rule.family]
    gate = Access(raw)
    oracle = None
    if rule.ideal:

        def oracle(i, j):
            # The true bit is disclosed only for a paid position of this ideal control.
            require(np.all((gate.mask[i] & (1 << j)) != 0), "Unpaid ideal disclosure")
            return privileged[i, j].astype(bool)

    decision = sequential(
        y,
        models[name, h],
        est.field(name, rule.late, rule.hard),
        rule.price(),
        mode,
        force,
        gate,
        oracle,
    )
    gate.match(decision)
    return decision.mask, decision


def verify(y, raw, est, models, ledger, outcomes, selected):
    for (tag, s), row in zip(labels(selected), selected, strict=True):
        name, mode, h, force = FAMILIES[s.family]
        mask, action = execute(y, raw, est, models, s, outcomes[name] if s.ideal else None)
        v = np.zeros_like(mask) if s.full else action.visits
        summary = next(evaluation(ledger, [s], mask[None, :], v[None, :], s.full))
        require(tag == row["tag"], "Unexpected tag")
        for key, z in summary.items():
            ok = abs(row[key] - z) < 1e-10 if type(z) is float else z == row[key]
            require(ok, "Decision changed " + key)
        if not s.full:
            repeated = solve(
                models[name, h],
                est.field(name, s.late, s.hard),
                [s.price()],
                mode,
                force,
                observations=outcomes[name if s.ideal else h],
            )
            require(
                np.array_equal(action.trace, repeated.trace[0])
                and np.array_equal(action.visits, repeated.visits[0]),
                "Different order or work",
            )
