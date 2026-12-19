"""Choose on check a fixed set of work contracts for every reader."""

import json

import numpy as np
import pandas as pd

from src.allowance import SCALE
from src.opportunity_net import distribution

from .common import write
from .hard_batch import groups, route
from .value_direct import Regression
from .value_read import BUDGETS, FOLDER, PICK, WEIGHTS, Calls, crop, menu, models

METHODS = ("law", "prefix", "independent", "forced", "raw", "half", "ridge", "tree")
DECISION = FOLDER / "budget.json"


def mode(k, method, weight):
    if method not in METHODS:
        raise ValueError(method)
    return dict(
        k=int(k),
        method=method,
        weight=float(weight),
        starter=method if method in ("raw", "half") else "fit",
        judge=0.25 if method in ("ridge", "tree") else float(weight),
        force=method == "forced",
    )


def forecast(m, d, r, option):
    w = option["weight"]
    if r is not None:
        z = r[:, :, 0] + w * r[:, :, 1]
    else:
        z = m.estimate(d, w, option["force"])
    if option["method"] == "independent":
        z = m.additive(z)
    if option["method"] == "prefix":
        z[:, ~m.prefix] = -1.0
    result = np.rint((z - z[:, :1]) * SCALE)
    if not np.isfinite(result).all() or abs(result).max() > 2**25:
        raise ValueError("Check decision units")
    return result.astype("i")


def aggregate(c, y):
    v = y.mean(0)
    return dict(
        n=len(y),
        em=v[0],
        f1=v[1],
        hit=v[2],
        joint=v[3],
        score=v[1] + 0.25 * v[2],
        late=int(c.late.sum()),
        late_f1=y[c.late, 1].mean(),
        late_hit=y[c.late, 2].mean(),
        hard=int(c.hard.sum()),
        hard_f1=y[c.hard, 1].mean(),
        hard_hit=y[c.hard, 2].mean(),
    )


def campaigns(c, k, options, net):
    x = crop(c.a, k)
    m = menu(x)
    prior = None
    active = None
    last = None
    r = None
    for option in options:
        if prior != option["starter"]:
            prior = option["starter"]
            d = distribution(net, x, k, prior).verify()
        key = option["method"]
        if active != key:
            active = key
            r = Regression(k, key).predict(x, m) if key in ("ridge", "tree") else None
        z = forecast(m, d, r, option)
        last = (option, m, d, z)
        yield last


def describe(c, blocks, m, choice, y, addr, take, values, cap):
    pays = m.cost[c.index, choice]
    paid = m.plan[c.index, choice]
    more = (paid > 0).sum(1)
    left = [cap * len(b) - int(pays[b].sum()) for b in blocks]
    if min(left) < 0:
        raise ValueError("Budget overrun")
    if np.any((take > 0) & (take != paid[c.index, addr])):
        raise ValueError("Unpurchased reply selected")
    mixed = (paid.max(1) != np.where(paid, paid, 20).min(1)) & (more > 1)
    alternate = (paid[c.index, m.opening[:, 0]] == 0) & (more > 0)
    return dict(
        cap=cap,
        tokens=pays.mean(),
        p95=np.quantile(pays, 0.95),
        reads=more.mean(),
        skip=(more == 0).mean(),
        groups=len(blocks),
        least=int(min(left)),
        saved=sum(left),
        different=mixed.mean(),
        elsewhere=alternate.mean(),
        retained=((more > 0) & (take == 0)).mean(),
        unseen=((more > 0) & (paid[c.index, addr] == 0)).mean(),
        input_value=values[c.index, choice].mean() / SCALE,
        **aggregate(c, y),
    )


def select():
    c = Calls("check")
    control = aggregate(c, c.baseline())
    print("Fixed eight", control, flush=True)
    net = models(json.loads(PICK.read_bytes())["chosen"])
    blocks = groups(c.a, c.split)
    scores = []
    for k in (2, 4, 8):
        variants = [mode(k, key, v) for key in METHODS for v in WEIGHTS]
        for op, m, law, value in campaigns(c, k, variants, net):
            for cap in BUDGETS:
                chosen, _ = route(blocks, m.cost, value, cap)
                y, j, s = c.trial(m, law, chosen, op["judge"], op["force"])
                record = describe(c, blocks, m, chosen, y, j, s, value, cap)
                scores.append(dict(**op, **record))
        print(k, len(scores), flush=True)
    write("value_check", scores)
    a = pd.DataFrame(scores)
    b = a.groupby(["k", "method", "weight"], as_index=False)[
        ["score", "f1", "hit", "tokens", "reads"]
    ].mean()
    b = b.sort_values(["score", "tokens", "weight"], ascending=[False, True, True])
    b = b.drop_duplicates(["k", "method"])
    write("value_weights", b.to_dict("records"))
    options = b[["k", "method", "weight"]]
    chosen = a.merge(options, on=["k", "method", "weight"], validate="many_to_one")
    chosen["qualified"] = (chosen.f1 >= control["f1"] - 0.01) & (
        chosen.hit >= control["hit"] - 0.01
    )
    chosen["proxy"] = chosen.tokens + 5 * chosen.k
    write("value_check_chosen", chosen.to_dict("records"))
    cols = [
        "k",
        "method",
        "weight",
        "cap",
        "score",
        "f1",
        "hit",
        "late_f1",
        "tokens",
        "reads",
        "proxy",
    ]
    fixed = chosen[chosen.cap == 96].sort_values(["score", "proxy"], ascending=[False, True])
    fast = chosen[chosen.qualified].sort_values(["proxy", "score"], ascending=[True, False])
    print(fixed[cols].round(5).to_string(index=False), flush=True)
    print("Fast", fast[cols].head(6).round(5).to_string(index=False), flush=True)

    def spec(t):
        return dict(**mode(t.k, t.method, t.weight), cap=int(t.cap))

    decision = dict(
        primary=spec(fixed.iloc[0]),
        fast=spec(fast.iloc[0]) if len(fast) else None,
        leading=spec(fixed[fixed.k == 8].iloc[0]),
        model=spec(fixed[fixed.method == "law"].iloc[0]),
        direct=spec(fixed[fixed.method.isin(["tree", "ridge"])].iloc[0]),
        all=[mode(x.k, x.method, x.weight) for x in options.itertuples()],
    )
    DECISION.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    print({k: v for k, v in decision.items() if k != "all"}, flush=True)


if __name__ == "__main__":
    select()
