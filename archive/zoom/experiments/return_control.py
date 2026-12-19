"""Separate the response, its calibration, the first budget and final ranking."""

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from src.offer_groups import EXPECTED
from src.opportunity_net import distribution
from src.second_offer import Sequence, subsequent, summarize, update
from src.second_plan import CAPS, first_width, limit, passes

from .common import write
from .hard_batch import groups
from .return_choice import DECISION, identifier, readers
from .return_fit import observe
from .value_eval import ci, resampling
from .value_group import balanced
from .value_protect import statistics
from .value_read import Calls
from .value_select import aggregate


def selections():
    plan = json.loads(DECISION.read_bytes())
    indexed = {identifier(op): op for op in plan["all"]}
    policies = {
        op["cap"]: indexed[op["id"]]
        for op in plan["links"]
        if op["family"] == "any" and op["criterion"] == "balanced"
    }
    if set(policies) != set(CAPS):
        raise KeyError("Missing validation choice")
    return policies


def category(first, j):
    response = first.reply.copy()
    response[:, 2:4] = [EXPECTED[j], 0.0]
    return replace(first, reply=response, code=np.full(len(response), j, "i"))


def surplus(s, first, law, blocks, blind, op):
    cap = op["cap"]
    fees = s.charges
    _, timing = limit(s, first, cap, blocks, blind, op, True)
    p = np.zeros(len(first.code))
    for b, item in zip(blocks, timing, strict=True):
        p[b] = item["price"] / 65536.0
    directions = np.array([1.0, op["weight"], op["stress"], op["weight"] * op["stress"]])
    price = p[:, None] * fees
    total = np.zeros(len(first.code))
    best = np.zeros((len(first.code), 2))
    paid = np.zeros_like(best)
    tower = np.zeros_like(blind)
    means = np.zeros_like(blind)
    bidx = s.index
    for j in range(len(EXPECTED)):
        o = category(first, j)
        _, _, _, norm = update(s, o, law)
        mass = law.null[bidx, s.lead, o.width - 1, j] * norm
        val = summarize(s, subsequent(s, o, law, op["coefficient"]))
        total += mass
        tower += mass[:, None, None] * val
        match = first.code == j
        means[match] = val[match]
        for level, score in enumerate((val @ directions, val @ directions - price)):
            slot = score.argmax(1)
            best[:, level] += mass * score[bidx, slot]
            paid[:, level] += mass * fees[bidx, slot]
    error = np.max(abs(tower - blind))
    np.testing.assert_allclose(total, 1.0, atol=2e-13, rtol=0.0)
    np.testing.assert_allclose(tower, blind, atol=2e-13, rtol=0.0)
    records = []
    for j, score in enumerate((blind @ directions, blind @ directions - price)):
        slot = score.argmax(1)
        gain = best[:, j] - score[bidx, slot]
        if gain.min() < -2.0e-12:
            raise AssertionError("Infeasible negative model value")
        records.append(
            dict(
                cap=cap,
                price=("zero", "blind")[j],
                rho=(p.mean() if j else 0.0),
                check=error,
                positive=(gain > 1.0e-10).mean(),
                mean=gain.mean(),
                maximum=gain.max(),
                blind=score[bidx, slot].mean(),
                adaptive=best[:, j].mean(),
                first=first.cost.mean(),
                second_blind=fees[bidx, slot].mean(),
                second_adaptive=paid[:, j].mean(),
            )
        )
    return records, means


def evaluate(split):
    c = Calls(split)
    models = readers()
    s = Sequence.from_inputs(c.a)
    law = distribution(models["net"], c.a, 8)
    blocks = groups(c.a, c.split)
    scores = []
    differences = []
    checks = []
    proj = resampling(c.cluster)
    for cap, op in selections().items():
        coeff = op["coefficient"]
        w = first_width(s, c.a, op["start"], cap, blocks, models["single"])
        first = observe(c, s, w)
        blind = passes(s, c.a, first, models, "blind", coeff, law)
        records, conditional = surplus(s, first, law, blocks, blind, dict(op, method="blind"))
        checks.extend(records)
        which, width = s.observed(first, c.raw, coeff)
        table = c.outcome(which, width)
        y = {}
        for rule in ("blind", "binned", "informed", "calibrated", "before", "after"):
            if rule == "blind":
                est = blind
            elif rule == "binned":
                est = conditional
            else:
                est = passes(s, c.a, first, models, rule, coeff, law)
            choice, _ = limit(s, first, cap, blocks, est, dict(op, method=rule))
            price = first.cost + s.charges[c.index, choice]
            if any(price[b].sum() > cap * len(b) for b in blocks):
                raise ValueError("Overspent")
            y[rule] = table[c.index, choice]
            result = aggregate(c, y[rule])
            scores.append(
                dict(
                    id=identifier(op),
                    method=rule,
                    cap=cap,
                    selected=op["method"],
                    first=first.cost.mean(),
                    tokens=price.mean(),
                    second=(choice > 0).mean(),
                    balanced=balanced(result),
                    **result,
                )
            )
        cols = list(y)
        stat = statistics(c, proj, np.stack(list(y.values()), axis=1))
        for metric, vals in stat.items():
            for i, method in enumerate(cols):
                for j, ref in enumerate(cols):
                    if i == j:
                        continue
                    differences.append(
                        dict(
                            cap=cap,
                            method=method,
                            ref=ref,
                            metric=metric,
                            selected=op["method"],
                            first=vals[0, i],
                            second=vals[0, j],
                            **ci(vals[:, i] - vals[:, j]),
                        )
                    )
        print(split, cap, records[-1], flush=True)
    name = "return_control_" + split
    write(name, scores)
    write(name + "_diff", differences)
    write(name + "_tower", checks)
    a = pd.DataFrame(scores)
    print(
        a[a.cap == 192][["method", "f1", "late_f1", "hard_f1", "balanced"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        evaluate(split)
