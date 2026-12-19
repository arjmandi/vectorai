"""Conditional execution on paired questions with reference policies and static frontiers."""

import argparse
import json

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.frontier import upper
from src.opportunity_net import distribution
from src.second_offer import Sequence
from src.second_plan import CAPS, COEFFICIENTS

from .common import write
from .return_choice import DECISION, DESCRIBE, grade, readers
from .return_fit import observe
from .value_data import ROOT
from .value_eval import ci, resampling
from .value_group import DECISION as PROTECT
from .value_protect import compare, fixed, statistics
from .value_read import Calls, menu


def score(split):
    c = Calls(split)
    plan = json.loads(DECISION.read_bytes())
    stem = "return_" + split
    detail = []
    timing = []
    out = {}
    paid = {}
    actions = {}
    for record, y, spend, j, lines in grade(c, plan["all"], True):
        k = record["id"]
        detail.append(record)
        out[k] = y
        paid[k] = spend
        actions[k] = j
        timing.extend(dict(id=k, **row) for row in lines)
    assert len(out) == len(plan["all"])
    write(stem + "_scores", detail)
    write(stem + "_blocks", timing)
    a = pd.DataFrame(detail)
    if split == "check":
        base = pd.read_csv(RESULTS / "return_search.csv").set_index("id")
        for measure in ("f1", "hit", "first", "tokens", "second", "reads", "balanced"):
            np.testing.assert_allclose(base.loc[a.id, measure], a[measure], atol=1.0e-12, rtol=0.0)
    links = pd.DataFrame(plan["links"])
    report = links.merge(a, how="left", on=["id", "cap"], validate="many_to_one")
    assert report.f1.notna().all()
    write(stem + "_report", report.to_dict("records"))
    select = report[
        (report.family == "any") & report.criterion.isin(["ordinary", "balanced", "strict"])
    ]
    print(select[["criterion", *DESCRIBE]].round(5).to_string(index=False), flush=True)
    np.savez_compressed(
        ROOT / (stem + ".npz"),
        labels=list(out),
        answers=np.stack(list(out.values())),
        keys=list(paid),
        effort=np.stack(list(paid.values())),
        choice=np.stack(list(actions.values())),
    )


def all_static(c):
    net = readers()["net"]
    law = distribution(net, c.a, 8)
    opts = json.loads(PROTECT.read_bytes())["all"]
    yield from fixed(c, menu(c.a), law, opts)
    s = Sequence.from_inputs(c.a)
    for begin in range(1, 5):
        widths = s.start(c.a, begin)
        first = observe(c, s, widths)
        costs = s.charges + first.cost[:, None]
        for coef in COEFFICIENTS:
            j, w = s.observed(first, c.raw, coef)
            name = [f"v{begin}_{coef:g}_{q}" for q in s.labels]
            yield name, c.outcome(j, w), costs


def audit(split):
    c = Calls(split)
    stem = "return_" + split
    with np.load(ROOT / (stem + ".npz")) as f:
        out = dict(zip(f["labels"].tolist(), f["answers"], strict=True))
        paid = dict(zip(f["keys"].tolist(), f["effort"], strict=True))
    with np.load(ROOT / f"protect_{split}.npz") as f:
        for name, y in zip(f["labels"].tolist(), f["answers"], strict=True):
            if name == "fixed8" or int(name.split("|")[-1]) in CAPS:
                if name in out:
                    raise ValueError("Duplicate policy")
                out[name] = y
    scores = compare(c, out, paid, stem)
    project = resampling(c.cluster)
    targets = project(np.column_stack(list(paid.values())))
    labels = []
    price = []
    values = []
    base = []
    for names, y, cost in all_static(c):
        labels.extend(names)
        price.append(project(cost))
        parts = statistics(c, project, y)
        values.append(parts)
        base.extend(
            dict(name=name, tokens=price[-1][0, i], **{k: v[0, i] for k, v in parts.items()})
            for i, name in enumerate(names)
        )
    assert len(set(labels)) == len(labels)
    write(stem + "_fixed", base)
    quota = np.column_stack(price)
    rows = []
    for metric, observed in scores.items():
        static = np.column_stack([x[metric] for x in values])
        mix = upper(quota, static, targets)
        for i, k in enumerate(paid):
            name, cap = k.split("|")
            rows.append(
                dict(
                    name=name,
                    cap=int(cap),
                    id=k,
                    metric=metric,
                    n=len(labels),
                    budget=targets[0, i],
                    score=observed[0, i],
                    fixed=mix.value[0, i],
                    left=labels[mix.left[0, i]],
                    right=labels[mix.right[0, i]],
                    right_weight=mix.weight[0, i],
                    **ci(observed[:, i] - mix.value[:, i]),
                )
            )
    write(stem + "_frontier", rows)
    summary = pd.DataFrame(rows)
    links = pd.DataFrame(json.loads(DECISION.read_bytes())["links"])
    all_ = links.merge(summary, on=["id", "cap"], validate="many_to_many")
    assert len(all_) == len(links) * len(scores)
    write(stem + "_mixture", all_.to_dict("records"))
    print(split, len(base), len(out), len(paid), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["check", "test", "adv"])
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    for split in args.splits:
        (audit if args.audit else score)(split)
