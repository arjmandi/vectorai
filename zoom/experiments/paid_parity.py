"""Replay only the requests of a new deployed reader. Compare its entire invoice with the reference."""

import json

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.paid_spans import process

from .common import write
from .hard_batch import CHOICE, groups
from .return_choice import DECISION, identifier, readers
from .value_data import ROOT
from .value_direct import Regression
from .value_group import DECISION as RISK
from .value_protect import identifier as protected
from .value_read import Calls, crop
from .value_select import DECISION as VALUE


def parameters():
    controls = json.loads(CHOICE.read_text())
    out = {}
    for cap in (80, 96, 112, 128, 160, 192, 224):
        out[f"single_{cap}"] = dict(strategy="single", weight=controls[str(cap)]["single"], cap=cap)
    for r in json.loads(VALUE.read_bytes())["all"]:
        if r["k"] == 8 and r["method"] in ("tree", "law", "forced"):
            out[f"value_{r['method']}_96"] = dict(strategy="value", cap=96, **r)
        if r["k"] == 4 and r["method"] == "tree":
            out["four_tree_128"] = dict(strategy="value", cap=128, **r)
    risk = json.loads(RISK.read_bytes())
    for r in (risk["first"], risk["fast"], dict(risk["fast"], cap=96)):
        out[f"{r['method']}_{r['cap']}"] = dict(strategy="risk", **r)
    plan = json.loads(DECISION.read_bytes())
    choices = {identifier(r): r for r in plan["all"]}
    for r in plan["links"]:
        if r["family"] == "any" and r["criterion"] == "balanced" and r["cap"] in (160, 192, 224):
            op = choices[r["id"]]
            out[f"return_{op['cap']}"] = dict(strategy="return", **op)
            if op["cap"] == 192:
                for name in ("after", "blind", "before", "informed"):
                    out["same_" + name] = dict(op, strategy="return", method=name)
    return out


def models():
    return dict(readers(), tree={k: Regression(k, "tree") for k in (4, 8)})


def check(split):
    c = Calls(split)
    plan, m = parameters(), models()
    blocks = groups(c.a, split)
    logs = []
    controls = pd.read_csv(RESULTS / f"return_control_{split}.csv")
    earlier = pd.read_csv(RESULTS / f"hard_batch_{split}.csv")
    for name, cfg in plan.items():
        rank = np.zeros(c.n, "i")
        width, fees, depth = [np.zeros(c.n, "i") for _ in range(3)]
        kind, cap = cfg["strategy"], cfg["cap"]
        worst = -np.inf
        for b in blocks:
            k = cfg.get("k", 8)
            a = crop({u: v[b] for u, v in c.a.items() if u not in ("ids", "rows")}, k)

            def dispatch(i, j, w, block=b):
                t = c.raw[block[i], j, w - 1]
                return t[:, :5], t[:, 6].astype(int)

            y = process(a, cfg, m, dispatch)
            rank[b], width[b], fees[b], depth[b] = y.rank, y.paid, y.tokens, y.visits
            worst = max(worst, y.tokens.sum() - len(b) * cap)
            left = np.where(y.paid, c.raw[b, y.rank, y.paid - 1, 0], c.a["starts"][b, y.rank])
            r = np.where(y.paid, c.raw[b, y.rank, y.paid - 1, 1], c.a["ends"][b, y.rank])
            np.testing.assert_array_equal(left, y.left)
            np.testing.assert_array_equal(r, y.right)
        grade = c.outcome(rank, width)
        checked = 0
        if name.startswith("same_") or kind == "single":
            if kind == "single":
                prior = earlier[(earlier.method == "single") & (earlier.cap == cap)].iloc[0]
            else:
                prior = controls[(controls.method == cfg["method"]) & (controls.cap == cap)].iloc[0]
            np.testing.assert_allclose(
                [grade[:, 1].mean(), grade[:, 2].mean(), fees.mean()],
                [prior.f1, prior.hit, prior.tokens],
                atol=2e-7,
                rtol=0.0,
            )
        else:
            if kind == "return":
                key, location = identifier(cfg), "return"
            elif kind == "risk":
                key, location = protected(cfg), "protect"
            else:
                key, location = f"{cfg['k']}_{cfg['method']}|{cap}", "value"
            with np.load(ROOT / f"{location}_{split}.npz") as f:
                idx = f["keys"].tolist().index(key)
                np.testing.assert_array_equal(
                    f["choice"][idx, :, -2:], np.column_stack([rank, width])
                )
                np.testing.assert_array_equal(f["effort"][idx], fees)
            checked = c.n
        logs.append(
            dict(
                name=name,
                kind=kind,
                n=c.n,
                cap=cap,
                per_item=checked,
                max_excess=worst,
                f1=grade[:, 1].mean(),
                hit=grade[:, 2].mean(),
                reads=depth.mean(),
                tokens=fees.mean(),
            )
        )
        print(name, checked, worst, flush=True)
    write(f"paid_parity_{split}", logs)


if __name__ == "__main__":
    check("check")
