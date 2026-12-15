"""Development selection with identical word rules across the entire credit comparison."""

import argparse
import json
import time
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from src.data import OUT
from src.excerpts import Aim
from src.reveal_view import Plan, display

from .common import write
from .first_learn import ARMS
from .phrase_policy import aims, settings
from .session_data import CAPS, CHOICE, HOME, REFERENCE, panel, references, strength, summarize

NEW = tuple(ARMS)
NAMES = ("direct", "local", "graph", *NEW)
TINY = ("pegasus", "soft_pegasus")
SHORT = ("bart", "soft_bart", "attention", "encoder", "effect", "measured")
SINGLE = (*TINY, *SHORT, "graph", "direct", "local", "soft_graph", "lexical", "position")
CONFIG = OUT / "first.json"


def options(j):
    base = aims(settings("graph"), "2")[j]
    out = [base]
    if j == 0:
        for (r, least), cost, (pair, focus), fee in product(
            ((2, 5), (3, 3)), (10.0, 18.0, 30.0), ((0.0, 0.0), (1.0, 1.0)), (0.0, 0.12)
        ):
            out.append(
                replace(base, runs=r, least=least, target=cost, pair=pair, focus=focus, fee=fee)
            )
    else:
        for n, target, (pair, focus), fee in product(
            (4, 6), (60.0, 95.0, 145.0), ((0.0, 0.0), (0.9, 0.5)), (0.0, 0.65)
        ):
            out.append(replace(base, runs=n, target=target, pair=pair, focus=focus, fee=fee))
    return list(dict.fromkeys(out))


def extract(row, z, j, aim, locked=()):
    u, g = aim.scores(z[:, j])
    return np.asarray(
        row.rule.select(u, g, CAPS[j], aim.runs, aim.least, aim.target, aim.fee, locked)[0], int
    )


def test_rules(rows, pred, j, grid, previous=None):
    value = np.zeros((len(rows), len(grid)))
    size = np.zeros_like(value)
    valid = np.array([bool(row.targets[j]) for row in rows])
    for i in np.flatnonzero(valid):
        anchor = () if previous is None else previous[i]
        for k, aim in enumerate(grid):
            ids = extract(rows[i], pred[i], j, aim, anchor)
            value[i, k] = rows[i].evaluate(ids, j)
            size[i, k] = len(ids)
    score = value[valid].mean(0)
    count = size[valid].mean(0)
    best = int(score.argmax())
    return grid[best], [
        dict(
            **asdict(q),
            index=k,
            value=score[k],
            words=count[k],
            n=int(valid.sum()),
            chosen=k == best,
        )
        for k, q in enumerate(grid)
    ]


def one(rows, arm):
    start = time.perf_counter()
    pred = strength("dev", arm)
    line = []
    stats = dict(arm=arm)
    result = {}

    def fit(mode, j, previous=None):
        best, scores = test_rules(rows, pred, j, options(j), previous)
        line.extend(dict(model=arm, view=mode, **v) for v in scores)
        stats[mode] = max(v["value"] for v in scores)
        result[mode] = asdict(best)
        return best

    early = fit("tiny", 0)
    previous = [extract(row, z, 0, early) for row, z in zip(rows, pred, strict=True)]
    fit("nested", 1, previous)
    fit("independent", 1)
    stats["equal"] = (stats["tiny"] + stats["nested"]) / 2
    write(f"first_grid_{arm}", line)
    p = HOME / "first" / f"choice-{arm}.json"
    p.write_text(json.dumps(dict(stats=stats, plans=result), indent=2) + "\n")
    print(round(time.perf_counter() - start, 1), stats, flush=True)


def choose():
    rows = panel("dev")
    data = {
        name: json.loads((HOME / "first" / f"choice-{name}.json").read_bytes()) for name in NAMES
    }
    summary = [v["stats"] for v in data.values()]
    best = {}

    def pick(label, measure, eligible):
        best[label] = max(eligible, key=lambda a: data[a]["stats"][measure])
        return best[label]

    hero = pick("primary", "equal", NAMES)
    pick("one", "equal", SINGLE)
    pick("first_bart", "equal", SHORT)
    pick("first_pegasus", "equal", TINY)
    pick("one_retrieval", "equal", ("graph", "direct", "local", "soft_graph"))
    small = pick("small", "tiny", NAMES)
    pick("long", "independent", NAMES)
    pick("tiny_long", "independent", TINY)
    pick("bart_long", "independent", SHORT)
    first = Aim(**data[small]["plans"]["tiny"])
    earlier = [extract(r, z, 0, first) for r, z in zip(rows, strength("dev", small), strict=True)]
    # Allow a different readout at the second step. Hold each long strategy fixed.
    for arm, record in data.items():
        pred = strength("dev", arm)
        grid = list(dict.fromkeys(Aim(**record["plans"][k]) for k in ("nested", "independent")))
        chosen, vals = test_rules(rows, pred, 1, grid, earlier)
        record["stats"]["pair"] = max(v["value"] for v in vals)
        record["plans"]["pair"] = asdict(chosen)
    pick("pair", "pair", NAMES)
    write("first_arms_dev", summary)
    chosen = dict(
        selection=best,
        plans={k: v["plans"] for k, v in data.items()},
        fixed=list(map(asdict, aims(settings("graph"), "2"))),
    )
    CONFIG.write_text(json.dumps(chosen, indent=2) + "\n")
    print(hero, best, flush=True)
    return chosen


def evaluate(part):
    config = json.loads(CONFIG.read_bytes())
    selection = config["selection"]
    base = [Aim(**q) for q in config["fixed"]]
    docs = panel(part)
    views = references(part)
    plan = Plan(**json.loads(CHOICE.read_text()))
    for arm in NAMES:
        pred = strength(part, arm)
        params = {k: Aim(**v) for k, v in config["plans"][arm].items()}
        for i, (r, z) in enumerate(zip(docs, pred, strict=True)):
            x = views[i]
            small = extract(r, z, 0, params["tiny"])
            nested = extract(r, z, 1, params["nested"], small)
            long = extract(r, z, 1, params["independent"])
            fixed = extract(r, z, 0, base[0])
            fixed_long = extract(r, z, 1, base[1], fixed)
            x[f"fixed_{arm}"] = [fixed, fixed_long]
            x[f"tuned_{arm}"] = [small, nested]
            x[f"free_{arm}"] = [small, long]
            if arm == selection["primary"]:
                pairs = tuple(q.scores(z[:, j]) for j, q in enumerate(base))
                session = plan.build(r.rule, *pairs)[0]
                x["whole_session"] = display(session.solve())
    small = selection["small"]
    late = selection["pair"]
    cfg = Aim(**config["plans"][late]["pair"])
    for i, (r, z) in enumerate(zip(docs, strength(part, late), strict=True)):
        x = views[i]
        first = x["tuned_" + small][0]
        x["paired_estimators"] = [first, extract(r, z, 1, cfg, first)]
        x["separate"] = [first, x["free_" + selection["long"]][1]]
        for k in ("primary", "one", "first_bart", "first_pegasus", "one_retrieval"):
            x[k] = x["tuned_" + selection[k]]
        x["fresh"] = x["free_" + selection["primary"]]
        for k, limits in [
            ("primary", True),
            ("one", True),
            ("paired_estimators", True),
            ("whole_session", False),
        ]:
            p, q = x[k]
            assert set(p) <= set(q) and len(p) <= CAPS[0] and len(q) <= CAPS[1]
            assert not r.rule.omitted(p) and not r.rule.omitted(q)
            if limits:
                for ids, limit in zip((p, q), (3, 6), strict=True):
                    assert 1 + np.sum(np.diff(ids) > 1) <= limit
        if "released" in x:
            for k, arm in [
                ("hybrid", selection["long"]),
                ("pegasus_only", selection["tiny_long"]),
                ("bart_long", selection["bart_long"]),
            ]:
                x[k] = [x["released"][0], x["free_" + arm][1]]
            x["generated_second"] = [first, x["released"][1]]
    # Addresses only, for inspection and for separate routing experiments.
    save = [
        "primary",
        "one",
        "first_bart",
        "first_pegasus",
        "one_retrieval",
        "paired_estimators",
        "separate",
        "fresh",
        "whole_session",
        "pegasus_only",
        "hybrid",
        "generated_second",
        "bart_long",
        "graph_all2",
        "direct_same",
        "released",
    ]
    items = {
        i: {
            k: [None if isinstance(v, str) else np.asarray(v, int).tolist() for v in x[k]]
            for k in save
            if k in x
        }
        for i, x in views.items()
    }
    (HOME / "first" / f"addresses-{part}.json").write_text(json.dumps(items))
    summarize(
        f"first_{part}",
        part,
        docs,
        views,
        "primary",
        comparators=[
            *REFERENCE,
            "primary",
            "one",
            "paired_estimators",
            "hybrid",
            "pegasus_only",
            "one_retrieval",
            "fixed_lexical",
            "fixed_encoder",
            "fixed_attention",
            "fixed_effect",
            "fixed_measured",
            "fixed_bart",
        ],
        store=save,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("grid", "choose", "dev", "test"))
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    if a.job == "grid":
        r = panel("dev")
        for arm in a.names or NAMES:
            if arm not in NAMES:
                raise ValueError(f"Unknown arm {arm}")
            one(r, arm)
    elif a.job == "choose":
        choose()
    else:
        evaluate(a.job)
