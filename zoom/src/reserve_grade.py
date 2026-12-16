"""Price curves and conditional-residual diagnostics for recoverable losses."""

import numpy as np

from .reserve import OUTCOMES, gap, residual
from .reserve_policy import PRIMARY
from .snell import require
from .snell_data import PREMIUM, Grades
from .snell_grade import frontier
from .snell_grade import queue as original
from .snell_policy import offline, select

REFERENCES = {
    "snell": (
        "option_protect_single_target",
        "option_protect_single_at100",
        "option_protect_single_safe100",
        "current_single_target",
        "current_split_target",
    ),
    "chime": ("fixed_winner_full_direct", "source_now_paid_target", "source_weight_paid_target"),
    "fusion": ("policy_winner_sum_paid_direct", "winner_sum_split_target"),
}


def queue(rules):
    return original(rules, PRIMARY, REFERENCES)


def diagnostics(panel, key, level, d, rule, z):
    err = residual(d[:, :-1], z)
    for k in range(8):
        v = err[:, k]
        y = d[:, k]
        mean = y.mean()
        mean2 = np.mean(v * v)
        yield dict(
            panel=panel,
            outcome=key,
            level=level,
            rule=rule,
            step=k + 1,
            n=len(v),
            zero=int((z[:, k] == 0).sum()),
            positive=int((y > 0).sum()),
            free_missed=int(((z[:, k] == 0) & (y > 0)).sum()),
            threshold=z[:, k].mean(),
            deficit=mean,
            predicted=mean - v.mean(),
            bias=v.mean(),
            absolute=np.mean(abs(v)),
            square=mean2,
        )


def confirm(panel, view, raw, ledger, models, rules, actions, info):
    x = view.replay(raw)
    predicted = {key: offline(x, models, key) for key in models}
    for key, g in rules.items():
        replay = select(view, predicted[g.model()], g)
        require(np.array_equal(actions[key][0], replay), "Paid actions changed on replay")
    grades = Grades.from_ledger(view, ledger)
    for level in range(len(PREMIUM)):
        for name in OUTCOMES:
            d = gap(grades, name, level)
            methods = [mode + "_" + name for mode in ("raw", "log", "divide", "whole")]
            if name == "protect":
                methods.append("current")
            items = {key: predicted[key, level] for key in methods}
            for rule, z in items.items():
                if not rule.startswith("raw_"):
                    require(z.min() > 0, "Positive rule lost the free action")
                info.extend(diagnostics(panel, name, level, d, rule, z))
            yield from frontier(panel, name, level, -d, items)


def inspect(rows):
    seen = set()
    for r in rows:
        index = tuple(r[k] for k in ("panel", "outcome", "level", "rule", "step"))
        n, zero, obs, missed = map(int, (r["n"], r["zero"], r["positive"], r["free_missed"]))
        target, forecast, bias, absolute, square = [
            float(r[k]) for k in ("deficit", "predicted", "bias", "absolute", "square")
        ]
        require(
            index not in seen
            and 0 <= missed <= min(zero, obs) <= max(zero, obs) <= n
            and (r["rule"].startswith("raw_") or zero == 0)
            and abs(target - forecast - bias) < 1e-10
            and abs(bias) <= absolute + 1e-10
            and absolute**2 <= square + 1e-10,
            "Bad residual summary",
        )
        seen.add(index)
    return len(seen)
