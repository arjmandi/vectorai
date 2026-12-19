"""Choose on three complete communities. Do not access any evaluation judgment during selection."""

import json
import sys
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import OUT
from src.discount_moves import CHOICES, DIRECT, SIMPLE, Estimate
from src.forum_zoom import WIDTHS, deals, feasible, menu
from src.nano_order import NAMES

from .common import write
from .forum_cases import Cases, Grade, Input, blocks, controls, join, plans
from .forum_index import DEV

RATIOS = (0.25, 0.5, 0.75, 1.0)
PRIMARY = 0.5
CALIBRATE = OUT / "forum"
ALL = (*CHOICES, "oracle")


def choice(name):
    return CALIBRATE / (name + ".json")


def method(key, d):
    return f"{key}@{d}"


def split(k):
    key, depth = k.split("@")
    return key, int(depth)


def datasets(proposal):
    data = {name: Input.read(name, proposal) for name in DEV}
    return {k: (v, Grade.read(v)) for k, v in data.items()}


def model(data, held=None):
    if not all(name in DEV for name in data):
        raise ValueError("Check calibration domains")
    base = {}
    for d in WIDTHS:
        parts = [Cases.fit(v, g, d) for name, (v, g) in data.items() if name != held]
        base[d] = Estimate(join(parts))
    return base


def paired(s, k, value, cap):
    ix = deals(value, s.price(), cap, k)
    counts = k[ix]
    tokens = s.price()[np.arange(len(counts)), np.searchsorted(np.unique(k), counts)]
    assert tokens.sum() <= cap
    return ix, tokens


@dataclass
class Proposal:
    value: np.ndarray
    paid: np.ndarray
    first: np.ndarray
    second: np.ndarray
    chosen: np.ndarray

    @classmethod
    def empty(cls, v):
        # The zero-order action is the original unobserved retrieval order.
        return cls(v.copy(), *[np.zeros(len(v), "i") for _ in range(4)])

    def record(self, at, key, d):
        return dict(
            task=at,
            method=method(key, d),
            name=key,
            d=d,
            n=len(self.value),
            tokens=self.paid.mean(),
            title=self.first.mean(),
            body=self.second.mean(),
            calls=(self.first + self.second).mean(),
            none=(self.first == 0).mean(),
            reopen=(self.second > 0).mean(),
            **dict(zip(NAMES, self.value.mean(0), strict=True)),
        )


def apply(b, g, estimates, depths, ratios):
    """Report each decision as if independently invoked. Use shared score replay to grade."""
    base = g.evaluate(np.broadcast_to(np.arange(32), (len(b.ids), 1, 32)))[:, 0]
    out = {(name, d, q): Proposal.empty(base) for name, d in depths for q in ratios}
    checks = []
    for j, sl in enumerate(blocks(len(b.ids))):
        n = sl.stop - sl.start
        budgets = {q: int(np.floor(b.bcost[sl, :16].sum() * q)) for q in ratios}
        jobs = {d: [] for d in WIDTHS}
        for key in out:
            name, d, q = key
            t = feasible(b.tcost[sl], budgets[q], d)
            if t:
                jobs[t].append(key)
        for t, group in jobs.items():
            if not group:
                continue
            s = b.opened(t, sl)
            k = np.array([a.count for a in menu(t)])
            # Unlimited-response tables are strictly for the oracle and evaluation.
            keys = sorted({key[0] for key in group if key[0] != "oracle"})
            start = clock()
            pred = estimates[t].predictions(s, keys)
            inference = clock() - start
            _, value, cost = plans(b, g, t, sl)
            if any(key[0] == "oracle" for key in group):
                pred["oracle"] = value[:, :, 0] - value[:, 0:1, 0]
            options = {}
            for name, d, q in group:
                label = (name, q)
                if label not in options:
                    options[label] = paired(s, k, pred[name], budgets[q])
                act, paid = options[label]
                a = out[name, d, q]
                a.first[sl] = t
                a.chosen[sl] = act
                a.second[sl] = k[act]
                a.paid[sl] = paid
                a.value[sl] = value[np.arange(n), act]
                np.testing.assert_array_equal(cost[np.arange(n), act], paid)
            checks.append(
                dict(
                    task=b.name,
                    start=sl.start,
                    block=j,
                    n=n,
                    d=t,
                    forecasts=len(keys),
                    plans=len(group),
                    seconds=inference,
                )
            )
    for (_name, _d, q), obj in out.items():
        assert all(
            obj.paid[sl].sum() <= fee for sl, fee in zip(blocks(len(b.ids)), b.fees(q), strict=True)
        )
    return out, checks


def select(df):
    t = df[df.name != "oracle"].groupby(["name", "d", "method"], as_index=False)["ndcg10"].mean()
    t = t.sort_values(["ndcg10", "method"], ascending=[False, True])

    def top(prefix):
        return t[t.name.str.startswith(prefix)].iloc[0].method

    transfer = top("transfer_")
    n, d = split(transfer)
    at = n.split("_")[-1]
    result = {
        "all": t.iloc[0].method,
        "transfer": transfer,
        "direct": top(DIRECT),
        "simple": top(SIMPLE),
        "maximum": top("max_"),
        "margin": top("gap_"),
        "constant": top("pooled"),
        "matched": method("original_" + at, d),
        "blend": method("average_" + at, d),
        "blind": method("blind_" + at, d),
        "oracle": method("oracle", d),
        "best_oracle": method("oracle", 32),
    }
    result["learned"] = top((*DIRECT, "transfer_", "average_", "original_", "blind_"))
    result["neighbors"] = top("original_")
    return result


def development(proposal):
    data = datasets(proposal)
    rows = []
    clocked = []
    fixed = []
    for name, (x, g) in data.items():
        a = clock()
        fitted = model(data, name)
        h = clock()
        outputs, times = apply(x, g, fitted, [(key, d) for key in ALL for d in WIDTHS], [PRIMARY])
        clocked.extend(times)
        for (key, d, _q), obj in outputs.items():
            rows.append(obj.record(name, key, d))
        names, totals, cost, calls = controls(x, g)
        for z, k in enumerate(names):
            fixed.append(
                dict(
                    task=name,
                    method=k,
                    calls=calls[z],
                    tokens=cost[:, z].mean(),
                    ndcg10=totals[:, z, 0].mean(),
                )
            )
        print(proposal, name, round(h - a, 2), round(clock() - h, 2), flush=True)
    tag = "forum_dev_" + proposal
    write(tag, rows)
    write(tag + "_controls", fixed)
    write(tag + "_offers", clocked)
    selected = select(pd.DataFrame(rows))
    CALIBRATE.mkdir(exist_ok=True, parents=True)
    choice(proposal).write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    print(selected, flush=True)


if __name__ == "__main__":
    for proposal in sys.argv[1:]:
        assert proposal in ("title", "full")
        development(proposal)
