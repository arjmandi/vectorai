"""Evaluate sequential address purchases against an equally priced update with no observation."""

import json
import sys
from dataclasses import replace
from itertools import product

import numpy as np

from src.data import RESULTS
from src.frontier import upper
from src.scan_budget import Prefix, allocation
from src.scan_return import Resume

from .common import write
from .rescan_choice import CAPS, DECISION, FIELDS, Trial, identifier
from .scan_eval import audit, decode
from .scan_select import SAVE, WEIGHTS, metrics
from .value_eval import ci, resampling


def run(split, verify=False):
    key = "rescan_" + split
    trial = Trial(split)
    p = trial.p
    c = p.c
    plan = json.loads(DECISION.read_bytes())
    simple = json.loads(SAVE.read_bytes())
    stored = {}
    stats = {}
    rows = []
    mesh = []

    def evaluate(rule, op):
        if isinstance(rule, Resume):
            name = identifier(rule, op["style"], op["weight"], op["cap"])
            count = trial.count(rule)
        else:
            name = str((rule, op["style"], op["weight"], op["cap"]))
            count = p.spans(rule)
        if name in stored:
            return stored[name], stats[name]
        tab = p.offers(op["style"], count)
        session = p.session(tab, allocation(tab[3], count, op["weight"]), op["cap"], count)
        detail = metrics(p, count, session)
        if verify and isinstance(rule, Resume):
            audit(p, op, count, session)
        y = c.outcome(*session[:2])
        opened = np.arange(8)[None, :] < count[:, None]
        size = (c.a["lengths"] * opened).sum(1)
        available = (c.gold * opened).sum(1)
        stored[name] = np.column_stack([y[:, 1], y[:, 2], available, size, count, *session[:2]])
        stats[name] = detail
        return stored[name], detail

    series = {}
    for tag, op in plan.items():
        rule = Resume(**{k: op[k] for k in FIELDS})
        data, summary = evaluate(rule, op)
        series[tag] = data
        rows.append(
            dict(
                tag=tag,
                name=identifier(rule, op["style"], op["weight"], op["cap"]),
                cap=op["cap"],
                verified=verify,
                **summary,
            )
        )
        if tag.startswith("adaptive_primary"):
            initial = trial.observe(rule)
            truth = np.where(c.gold.any(1), c.gold.argmax(1), 8)
            for steps in (0, 1, 2, 4, 8, 16, 64, 256, 1024, 65536):
                rc = replace(rule, steps=steps)
                values = trial.observe(rc)
                out, summary = evaluate(rc, op)
                loss = -np.log(values[c.index, truth].clip(min=1e-12)).mean()
                target = np.eye(9)[truth]
                mesh.append(
                    dict(
                        tag=tag,
                        steps=steps,
                        worst=abs(values - initial).max(),
                        variation=abs(values - initial).sum(1).mean() * 0.5,
                        changed=(out[:, 4] != data[:, 4]).sum(),
                        answer=(out[:, 5:] != data[:, 5:]).any(1).sum(),
                        nll=loss,
                        brier=np.square(target - values).sum(1).mean(),
                        **summary,
                    )
                )
    write(key + "_summary", rows)
    write(key + "_grid", mesh)
    models = []
    for start in range(1, 4):
        for kind in ("prior", "local", "rich"):
            y = trial.observe(Resume(start, kind, 3))
            target = np.eye(9)[np.where(c.gold.any(1), c.gold.argmax(1), 8)]
            models.append(
                dict(
                    start=start,
                    method=kind,
                    n=c.n,
                    nll=-(target * np.log(y.clip(min=1e-12))).sum(1).mean(),
                    brier=np.square(target - y).sum(1).mean(),
                    hit=target[c.index, y.argmax(1)].mean(),
                )
            )
    write(key + "_calibration", models)
    diff = []
    frontier = []
    for cap in CAPS:
        print(split, cap, len(stored), flush=True)
        for t in ("prior", "overall_primary", "overall_strict", "gap_primary", "fixed_primary"):
            cfg = simple[f"{t}_{cap}"]
            series["single_" + t + "_" + str(cap)] = evaluate(decode(cfg), cfg)[0]
        selected = [t for t in series if t.endswith("_" + str(cap))]
        fixed = []
        for k, style, w in product(range(1, 9), ("reuse", "fit"), WEIGHTS):
            op = dict(style=style, weight=w, cap=cap)
            fixed.append(evaluate(Prefix("fixed", k), op)[0])
        x = np.stack([series[t] for t in selected] + fixed, 1)[:, :, :5]
        start = len(selected)
        m = resampling(c.cluster)(x).reshape(5001, x.shape[1], 5)
        for label, mask in (("all", np.ones(c.n, bool)), ("late", c.late), ("hard", c.hard)):
            if not np.any(mask):
                continue
            y = (
                m
                if label == "all"
                else resampling(c.cluster[mask])(x[mask]).reshape(5001, x.shape[1], 5)
            )
            for j, metric in enumerate(("f1", "hit", "available", "scanned", "locations")):
                if j < 3:
                    for idx, measure in ((3, "scanned"), (4, "locations")):
                        mix = upper(m[:, start:, idx], y[:, start:, j], m[:, :start, idx])
                        for l0, tag in enumerate(selected):
                            if not tag.startswith(("adaptive_", "amount")):
                                continue
                            delta = y[:, l0, j] - mix.value[:, l0]
                            frontier.append(
                                dict(
                                    tag=tag,
                                    subset=label,
                                    n=int(mask.sum()),
                                    resource=measure,
                                    metric=metric,
                                    own=y[0, l0, j],
                                    fixed=mix.value[0, l0],
                                    **ci(delta),
                                )
                            )
                for k, tag in enumerate(selected):
                    if not tag.startswith(("adaptive_", "amount")):
                        continue
                    peers = ["blind_" + tag] + [
                        f"{u}_{cap}"
                        for u in (
                            "single_prior",
                            "single_overall_primary",
                            "prior_primary",
                            "gap_primary",
                            "uniform_primary",
                            "local_primary",
                            "rich_primary",
                            "single_gap_primary",
                            "single_overall_strict",
                            "single_fixed_primary",
                        )
                    ]
                    for ref in peers:
                        if tag == ref:
                            continue
                        delta = y[:, k, j] - y[:, selected.index(ref), j]
                        diff.append(
                            dict(
                                tag=tag,
                                subset=label,
                                n=int(mask.sum()),
                                reference=ref,
                                metric=metric,
                                **ci(delta),
                            )
                        )
    write(key + "_frontier", frontier)
    write(key + "_diff", diff)
    interest = [t for t in series if "primary" in t or t.startswith(("adaptive_", "single_"))]
    np.savez_compressed(
        RESULTS / (key + "_choices.npz"),
        ids=interest,
        calls=np.stack([series[t][:, 3:] for t in interest]).astype("i"),
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split, split == "check")
