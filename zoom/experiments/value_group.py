"""Train-free validation choice of difficult-source prices and terminal rules."""

import json
from itertools import product

import numpy as np
import pandas as pd

from src.allowance import SCALE as PREVIOUS
from src.offer_groups import METHODS, PRICES, SCALE, bid, components, pricing
from src.opportunity_net import distribution

from .common import write
from .hard_batch import groups, route
from .value_read import FOLDER, PICK, WEIGHTS, Calls, menu, models
from .value_select import aggregate, describe

CAPS = (64, 80, 96, 128, 160, 192, 224, 256)
DECISION = FOLDER / "protect.json"
KEYS = ["method", "eta", "weight"]
COLS = [
    "method",
    "eta",
    "weight",
    "cap",
    "tokens",
    "f1",
    "late_f1",
    "hard_f1",
    "balanced",
    "hit",
    "qualified",
]


def balanced(x):
    return 0.6 * x["f1"] + 0.2 * (x["late_f1"] + x["hard_f1"])


def grades(c, m, net, options, track=False):
    control = aggregate(c, c.baseline())
    blocks = groups(c.a, c.split)
    law = distribution(net, c.a, 8).verify()
    old = None
    for op in options:
        method, eta, w = (op[k] for k in KEYS)
        label = (method, eta if method == "tilt" else 0)
        if label != old:
            print("Rule", label, flush=True)
            reward = pricing(c.a, m, law, *label)
            parts = components(m, reward.moments(m.plan))
            old = label
        z = bid(m, parts, method, w, eta)
        for cap in CAPS:
            pick, times = route(blocks, m.cost, z, cap, collect=track)
            t = m.plan[c.index, pick]
            which, width = reward.replay(t, c.x, c.raw)
            y = c.outcome(which, width)
            stats = describe(c, blocks, m, pick, y, which, width, z * (PREVIOUS // SCALE), cap)
            forecast = parts[c.index, pick, 0].mean(0)
            if method == "margin":
                hj, hw = reward.replay(t, c.x)
                cat = c.outcome(hj, hw)
                freq = np.mean(which != hj)
            else:
                cat = y
                freq = 0.0
            grade = dict(
                **op,
                **stats,
                balanced=balanced(stats),
                qualified=(
                    stats["f1"] >= control["f1"] - 0.01 and stats["hit"] >= control["hit"] - 0.01
                ),
                projected_joint=forecast[0],
                projected_hit=forecast[1],
                category_joint=cat[:, 3].mean(),
                category_f1=cat[:, 1].mean(),
                category_hit=cat[:, 2].mean(),
                rank_change=freq,
            )
            yield grade, y, np.column_stack([pick, which, width]), m.cost[c.index, pick], times


def select():
    c = Calls("check")
    control = aggregate(c, c.baseline())
    print("Fixed eight", control, flush=True)
    net = models(json.loads(PICK.read_bytes())["chosen"])
    m = menu(c.a)
    options = [dict(method=x, eta=y, weight=z) for x, y, z in product(METHODS, PRICES, WEIGHTS)]
    details = [t[0] for t in grades(c, m, net, options)]
    write("protect_search", details)
    a = pd.DataFrame(details)
    r = (
        a[a.cap >= 96]
        .groupby(KEYS, as_index=False)[["balanced", "score", "f1", "hit", "tokens"]]
        .mean()
    )
    top = []
    for field in ("balanced", "score"):
        b = r if field == "balanced" else r[r.eta == 0]
        b = b.sort_values([field, "f1", "tokens"], ascending=[False, False, True], kind="stable")
        top.append(b.drop_duplicates("method").assign(criterion=field))
        cands = a if field == "balanced" else a[a.eta == 0]
        alt = cands.sort_values(
            [field, "f1", "tokens"], ascending=[False, False, True], kind="stable"
        )
        write(
            "protect_flexible_" + field, alt.drop_duplicates(["cap", "method"]).to_dict("records")
        )
    selected = pd.concat(top, ignore_index=True)
    write("protect_coeff", selected.to_dict("records"))
    frozen = selected[KEYS].drop_duplicates().sort_values(KEYS)
    b = a.merge(frozen, on=KEYS, validate="many_to_one")
    write("protect_check_chosen", b.to_dict("records"))
    best = b.sort_values(
        ["balanced", "f1", "tokens"], ascending=[False, False, True], kind="stable"
    )
    fast = b[b.qualified].sort_values(["tokens", "f1"], ascending=[True, False], kind="stable")

    def spec(t):
        return dict(method=t.method, eta=int(t.eta), weight=float(t.weight), cap=int(t.cap))

    decision = dict(
        all=frozen.to_dict("records"),
        fast=spec(fast.iloc[0]) if len(fast) else None,
        first=spec(best[best.cap == 96].iloc[0]),
        second=spec(best[best.cap == 160].iloc[0]),
    )
    DECISION.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    print(best[best.cap.isin([96, 160])][COLS].round(5).to_string(index=False), flush=True)
    print("Fast", fast[COLS].head(5).round(5).to_string(index=False), flush=True)
    print({k: v for k, v in decision.items() if k != "all"}, flush=True)


if __name__ == "__main__":
    select()
