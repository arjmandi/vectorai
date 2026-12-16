"""Compute decisions over every pair of prices without replaying every pair individually."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .beacon import require
from .beacon_field import PREMIUM, PRICES, SIZE
from .beacon_search import CAPPED, leaders
from .beacon_search import RULES as CHOICES
from .chime_fit import NAMES, positions
from .fusion import TARGETS, bins, live, replay, sums
from .trail import Access
from .trail_policy import metrics

FORMS = ("paid", "single", "split")
GROUPS = {
    name + "_" + model + "_" + form: (name, model, form)
    for name, model, form in product(NAMES, TARGETS, FORMS)
}
STATS = (
    "reads",
    "tokens",
    "f1",
    "source",
    "f1_delta",
    "source_delta",
    "late_delta",
    "hard_delta",
    "equal",
)


@dataclass(frozen=True)
class Setting:
    family: str
    late: int = 0
    hard: int = 0
    opening: int = -1
    step: int = 0
    full: bool = False

    def checked(self):
        require(
            self.family in GROUPS
            and type(self.full) is bool
            and all(type(x) is int and x in PREMIUM for x in (self.late, self.hard))
            and type(self.step) is int
            and type(self.opening) is int
            and -1 <= self.opening < len(PRICES)
            and 0 <= self.step < len(PRICES),
            "Unknown decision",
        )
        form = GROUPS[self.family][2]
        if self.full:
            require(self.late == self.hard == self.step == 0 and self.opening == -1, "Bad fallback")
        else:
            require(
                (self.opening == -1) == (form == "paid")
                and (form != "single" or self.step == self.opening),
                "Mismatched prices",
            )
        return self

    def price(self):
        return None if self.opening < 0 else PRICES[self.opening], PRICES[self.step]


def labels(selected):
    require(
        len(selected) == len(GROUPS) * (len(CHOICES) + len(CAPPED))
        and {(t["family"], t["tag"]) for t in selected}
        == set(product(GROUPS, (*CHOICES, *CAPPED))),
        "Selection missing",
    )
    return [
        (v["tag"], Setting(**{k: v[k] for k in Setting.__dataclass_fields__}).checked())
        for v in selected
    ]


def all_values(ledger, gap, masks, prices):
    # The first column means always buy the first passage, the other columns use its price.
    n = ledger.n
    indices = bins(gap, prices)
    rows = np.arange(n)
    num = len(prices)
    require(masks.shape == (num, n) and masks.dtype == np.uint8, "Wrong mandatory masks")
    result = {}
    for key in STATS:
        if key == "reads":
            total = SIZE[masks]
            base = np.zeros(n)
            keep = None
        else:
            keep = (
                ledger.flags[:, 2 if key == "late_delta" else 3]
                if key in ("late_delta", "hard_delta")
                else None
            )
            metric = "f1" if keep is not None else key.split("_")[0]
            grades = getattr(ledger, metric)
            total = grades[rows, masks].astype(float)
            base = grades[:, 0].astype(float)
            if key.endswith("_delta"):
                total -= grades[:, -1]
                base -= grades[:, -1]
        if keep is not None:
            total *= keep
            base *= keep
        joint = sums(base, total, indices, num)
        result[key] = np.column_stack((total.sum(1), joint)) / (n if keep is None else keep.sum())
    result["worst"] = np.minimum.reduce([result[k] for k in STATS if k.endswith("_delta")])
    return result


def direct(view, raw):
    return {
        name: view.chance(name, "direct", *positions(view.y), raw.reshape(-1, 7)).reshape(-1, 8)
        for name in NAMES
    }


def full_scores(ledger):
    both = metrics(ledger, np.full((1, ledger.n), 255, np.uint8))
    return {k: float(both[k][0]) for k in (*STATS, "worst")}


def grid(est, prob, ledger, name, model, prices=PRICES, premiums=PREMIUM):
    require(name in NAMES and model in TARGETS, "Bad candidate")
    priors = getattr(est, name)
    steps = [PRICES.index(x) for x in prices]
    for late, hard in product(premiums, repeat=2):
        field = est.field(name, late, hard)
        x, masks = replay(priors, field, prob[name], model, prices)
        stats = all_values(ledger, x, masks, prices)
        for j, step in enumerate(steps):
            for col, first in enumerate((-1, *steps)):
                values = {k: float(v[j, col]) for k, v in stats.items()}
                forms = (
                    ("paid",) if col == 0 else ("split", "single") if first == step else ("split",)
                )
                for form in forms:
                    yield dict(
                        family=name + "_" + model + "_" + form,
                        late=late,
                        hard=hard,
                        opening=first,
                        step=step,
                        full=False,
                        **values,
                    )
    for form in FORMS:
        yield dict(
            **asdict(Setting(name + "_" + model + "_" + form, full=True)), **full_scores(ledger)
        )


def execute(est, raw, view, name, model, late, hard, opening, continuation, level="direct"):
    gate = Access(raw)
    action = live(
        getattr(est, name),
        est.field(name, late, hard),
        model,
        opening,
        continuation,
        gate,
        lambda i, j, x: view.chance(name, level, i, j, x),
    )
    gate.match(action)
    return action


def serve(est, raw, view, setting):
    g = setting.checked()
    if g.full:
        return np.full(len(raw), 255, np.uint8), None
    name, model, _ = GROUPS[g.family]
    decision = execute(est, raw, view, name, model, g.late, g.hard, *g.price())
    return decision.mask, decision


def verify(est, view, raw, ledger, selected):
    for (tag, rule), row in zip(labels(selected), selected, strict=True):
        masks, act = serve(est, raw, view, rule)
        if act is not None:
            require(np.array_equal(act.billed, ledger.choose(masks)["tokens"]), "Unpaid inspection")
        z = metrics(ledger, masks[None])
        require(
            tag == row["tag"] and all(abs(row[k] - z[k][0]) < 1e-10 for k in (*STATS, "worst")),
            "Different design outcome",
        )


def choose(rows):
    for form in FORMS:
        choices = [v for v in rows if v["family"].endswith("_" + form)]
        yield from leaders(choices)
