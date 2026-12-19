"""Frozen readers with four new address rankings and two previous controls."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import softmax

from .beacon import require
from .gather import SIZE, VIEWS
from .overtake import BONUS, FEES, GOALS, PREMIUMS, PRICES, RULES, Policy
from .yardstick import NAMES as BEFORE

ORDERED = tuple(reversed(VIEWS))
ACTIONS = ("gain", "trade", "source", "time")
READY = tuple((v, c, "shortfall") for v in ORDERED for c in ACTIONS)
NAMES = tuple("word_" + "_".join((*a, tag)) for a in READY for tag in GOALS)
PRIMARY = NAMES[0]
CAP = NAMES[3]
OLD = ("legacy_bag", "legacy_field")
MATCH = tuple("pair_" + k for k in (*ORDERED, *OLD, "force", *ACTIONS[1:]))
ORDER = (*NAMES, *MATCH)
PREVIOUS = ("field_trade_shortfall_guard", "bag_gain_shortfall_guard")
PROFILES = tuple((k, u, v) for k in (*ORDERED, "raw") for u, v in PREMIUMS)
CONFIG = tuple((k, u, v, t, j) for k, u, v in PROFILES for t in range(len(BONUS)) for j in range(9))
EXTRA = tuple("word_fixed_" + "_".join(map(str, row)) for row in CONFIG)
FIXED = (*BEFORE, *EXTRA)


def raw_rank(matrix):
    require(
        matrix.ndim == 3 and matrix.shape[1:] == (8, SIZE) and np.isfinite(matrix).all(),
        "Bad matches",
    )
    p = softmax(matrix[:, :, 0].astype(float), axis=1)
    return p.clip(1e-14, 1 - 1e-14)


@dataclass(frozen=True)
class Recipe(Policy):
    def checked(self):
        require(
            self.view in (*ORDERED, *OLD) and self.reason == "shortfall" and self.rule in RULES,
            "Unknown forecast",
        )
        # Validate all prices and multipliers in the common decision table.
        Policy(
            "field", self.rule, self.reason, self.u, self.v, self.tilt, self.start, self.step
        ).checked()
        return self


def decision(row):
    return Recipe(**{k: row[k] for k in Recipe.__dataclass_fields__}).checked()


def plan(settings):
    out = {}
    for k, row in zip(NAMES, settings, strict=True):
        p = decision(row)
        require(
            k == row["name"] == "word_" + "_".join((p.view, p.rule, p.reason, row["tag"]))
            and row["bonus"] == BONUS[p.tilt]
            and row["opening"] == FEES[p.start]
            and row["price"] == PRICES[p.step]
            and row["fallback"]
            == int(not row["met"] and row["tag"] in ("guard", "point", "tokens"))
            and (not row["fallback"] or p.tilt == 0),
            "Selection changed",
        )
        out[k] = (p, 8 if row["fallback"] else None)
    a = next(out[s][0] for s in (PRIMARY, NAMES[1], CAP) if out[s][1] is None)
    for v in (*ORDERED, *OLD):
        out["pair_" + v] = (replace(a, view=v).checked(), None)
    out["pair_force"] = (replace(a, start=0), None)
    for r in ACTIONS[1:]:
        out["pair_" + r] = (replace(a, rule=r), None)
    require(tuple(out) == ORDER and len(set(FIXED)) == len(FIXED), "Missing comparisons")
    return out
