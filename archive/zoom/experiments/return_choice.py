"""Conditional choices selected on check only. No test sweep."""

import json
from itertools import product

import numpy as np
import pandas as pd

from src.opportunity_net import distribution
from src.second_features import Transfer, features, posterior
from src.second_offer import Sequence
from src.second_plan import (
    CAPS,
    COEFFICIENTS,
    DEFAULTS,
    METHODS,
    STARTS,
    STRESS,
    WEIGHTS,
    first_width,
    limit,
    passes,
    possible,
)

from .action_fit import Model
from .common import write
from .hard_batch import groups
from .return_fit import FOLDER, observe
from .value_group import balanced
from .value_read import PICK, Calls, models
from .value_select import aggregate

DECISION = FOLDER / "policy.json"
KEYS = ["cap", "start", "coefficient", "method", "stress", "weight", "arm"]
DESCRIBE = [*KEYS, "f1", "hit", "late_f1", "hard_f1", "balanced", "qualified", "both"]


def readers():
    return dict(
        net=models(json.loads(PICK.read_bytes())["chosen"]),
        single=Model("single"),
        before=Transfer(FOLDER, "before"),
        after=Transfer(FOLDER, "after"),
        coef=np.load(FOLDER / "coef.npy"),
    )


def options():
    rows = []
    for cap, start, coeff, method in product(CAPS, STARTS, COEFFICIENTS, METHODS):
        if not possible(start, cap):
            continue
        base = dict(cap=cap, start=start, coefficient=coeff, method=method)
        if method == "gate":
            for prefix, w in product(("r1", "p2", "p3", "p7"), range(1, 5)):
                rows.append(dict(**base, stress=0, weight=0.0, arm=f"{prefix}.{w}"))
        else:
            for stress, weight in product(STRESS, WEIGHTS):
                rows.append(dict(**base, stress=stress, weight=weight, arm="any"))
    return rows


def identifier(op):
    return f"{op['start']}_{op['coefficient']:g}_{op['method']}_{op['stress']}_{op['weight']:g}_{op['arm']}|{op['cap']}"


def grade(c, opts, track=False):
    m = readers()
    control = aggregate(c, c.baseline())
    print("Fixed eight", control, flush=True)
    s = Sequence.from_inputs(c.a)
    blocks = groups(c.a, c.split)
    law = distribution(m["net"], c.a, 8).verify()
    for start in sorted({op["start"] for op in opts}):
        rows = [op for op in opts if op["start"] == start]
        print("First", start, len(rows), flush=True)
        amount = {}
        for cap in sorted({r["cap"] for r in rows}):
            w = first_width(s, c.a, start, cap, blocks, m["single"])
            amount[cap] = w
        distinct = {v.tobytes() for v in amount.values()}
        for z in sorted(distinct):
            subset = [r for r in rows if amount[r["cap"]].tobytes() == z]
            first = observe(c, s, amount[subset[0]["cap"]])
            after = features(c.a, s, first, True)
            post = posterior(after, m["coef"])
            learned = {
                name: m[name].estimate(after if name == "after" else features(c.a, s, first, False))
                for name in ("after", "before")
            }
            for serial, coeff in enumerate(COEFFICIENTS):
                eligible = [r for r in subset if r["coefficient"] == coeff]
                if not eligible:
                    continue
                addr, used = s.observed(first, c.raw, coeff)
                table = c.outcome(addr, used)
                for method in METHODS:
                    actions = [r for r in eligible if r["method"] == method]
                    if not actions:
                        continue
                    parts = None
                    if method in learned:
                        parts = learned[method][:, serial]
                    elif method != "gate":
                        parts = passes(s, c.a, first, m, method, coeff, law, post)
                    for op in actions:
                        cap = op["cap"]
                        chosen, details = limit(s, first, cap, blocks, parts, op, track)
                        loc = s.index, chosen
                        y = table[loc]
                        prices = first.cost + s.charges[loc]
                        d = aggregate(c, y)
                        item = dict(
                            id=identifier(op),
                            **op,
                            **d,
                            balanced=balanced(d),
                            qualified=d["f1"] >= control["f1"] - 0.01
                            and d["hit"] >= control["hit"] - 0.01,
                            both=d["f1"] >= control["f1"] and d["hit"] >= control["hit"],
                            tokens=prices.mean(),
                            first=first.cost.mean(),
                            second=(chosen != 0).mean(),
                            reads=1 + np.count_nonzero(s.plan[loc]) / c.n,
                            altered=(addr[loc] != s.lead).mean(),
                        )
                        selected = None
                        if track:
                            paid = s.plan[loc]
                            i, j = np.nonzero(paid)
                            new = np.full((c.n, 8, 5), np.nan)
                            new[i, j] = c.raw[i, j, paid[i, j] - 1, :5]
                            expected = s.finish(first, paid, new, coeff)
                            np.testing.assert_array_equal(expected, (addr[loc], used[loc]))
                            left = np.array([cap * len(b) - int(prices[b].sum()) for b in blocks])
                            if left.min() < 0:
                                raise AssertionError("Overspent")
                            item.update(
                                p95=np.quantile(prices, 0.95), minimum=left.min(), saved=left.sum()
                            )
                            selected = np.column_stack([first.width, chosen, addr[loc], used[loc]])
                        yield item, y, prices, selected, details


def winners(a):
    rows = []
    for method in (*METHODS, "any"):
        g = a if method == "any" else a[a.method == method]
        for cap in CAPS:
            sub = g[g.cap == cap]
            for criterion in DEFAULTS:
                if criterion == "balanced":
                    t = sub[sub.qualified] if sub.qualified.any() else sub
                elif criterion == "strict":
                    t = sub[sub.both]
                elif criterion == "ordinary":
                    t = sub
                else:
                    t = sub[sub.stress == 0]
                if not len(t):
                    continue
                field = "score" if criterion.startswith("ordinary") else "balanced"
                best = (
                    t.sort_values(
                        [field, "f1", "tokens"], ascending=[False, False, True], kind="stable"
                    )
                    .iloc[0]
                    .to_dict()
                )
                rows.append(dict(family=method, criterion=criterion, **best))
    return pd.DataFrame(rows)


def main():
    c = Calls("check")
    trials = options()
    assert len({identifier(z) for z in trials}) == len(trials)
    scores = [r[0] for r in grade(c, trials)]
    write("return_search", scores)
    top = winners(pd.DataFrame(scores))
    write("return_selection", top.to_dict("records"))
    win = top[top.family == "any"]
    print(win[["criterion", *DESCRIBE]].round(5).to_string(index=False), flush=True)
    choice = top.drop_duplicates("id")[KEYS]
    plan = dict(
        all=choice.to_dict("records"),
        links=top[["family", "criterion", "id", "cap"]].to_dict("records"),
    )
    DECISION.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
