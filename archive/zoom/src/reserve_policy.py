"""Use exactly the previous price-selection rules with the new predictions."""

from dataclasses import dataclass

import numpy as np

from .beacon_panel import result_table
from .fusion_policy import STATS
from .reserve import NAMES, SPLIT
from .snell import require
from .snell_policy import (
    FORMS,
    TAGS,
    Policy,
    choose,
    execute,
    fallback,
    grid,
)

ALL = {
    name + "_" + kind: (name, kind)
    for name in NAMES
    for kind in (FORMS if name in SPLIT else ("single",))
}
PRIMARY = "reserve_log_protect_single_target"


def template(name):
    """The frozen grid helper uses its name only to decide which price axes to include."""
    require(name in NAMES, "Unknown fitting rule")
    return "option_protect" if name in SPLIT else "inside"


@dataclass(frozen=True)
class Setting(Policy):
    def check(self):
        require(self.family in ALL, "Unknown price class")
        name, kind = ALL[self.family]
        Policy(template(name) + "_" + kind, self.level, self.start, self.price, self.fixed).check()
        return self

    def model(self):
        return ALL[self.family][0], self.level


def register(selected):
    require(
        len(selected) == len(ALL) * len(TAGS)
        and {(v["family"], v["tag"]) for v in selected} == {(n, t) for n in ALL for t in TAGS},
        "Incomplete price decisions",
    )
    return {
        "reserve_" + v["family"] + "_" + v["tag"]: Setting(
            **{k: v[k] for k in Setting.__dataclass_fields__}
        ).check()
        for v in selected
    }


def renamed(values, name):
    tag = template(name) + "_"
    for row in values:
        require(row["family"].startswith(tag), "Unexpected grid label")
        yield dict(row, family=name + "_" + row["family"][len(tag) :])


def search(view, ledger, name, table, prices):
    # This reuses the scoring, binning, fallback and tie rules. All inputs in table
    # were computed by this study's own models under their real method names.
    marker = template(name)
    rows = []
    for level, z in enumerate(table):
        if not name.startswith("raw_"):
            require(np.min(z) > 0, "Free observation suppressed")
        rows.extend(grid(view, ledger, marker, level, z, prices))
    rows.extend(fallback(view, ledger, marker))
    winners = list(choose(rows, marker))
    return list(renamed(rows, name)), list(renamed(winners, name))


def verify(view, raw, ledger, models, selected):
    rules = register(selected)
    for g, v in zip(rules.values(), selected, strict=True):
        act, _ = execute(view, raw, models, g)
        require(np.array_equal(act.billed, ledger.choose(act.mask)["tokens"]), "Bad design bill")
        scores = result_table(ledger, act.mask[None])
        require(
            all(abs(scores[k][0] - v[k]) < 1e-10 for k in (*STATS, "worst")),
            "Different design outcome",
        )
