"""Replay the frozen candidate-level access methods. Count all actual payments."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import Access, Policy, blocks, buy, invoice
from src.nano_order import NAMES

from .access_select import DEST, order, shared_results
from .common import write
from .forum_bids import RATIOS
from .forum_cases import Grade, Input
from .forum_eval import store
from .forum_index import TEST


def prior_controls(stage, x, g, policy):
    with np.load(store(x.name, "forum_b_full")) as f:
        n = int(f["nfixed"])
        assert n == 239
        keys = list(f["keys"][:n])
        old = f["keys"].tolist()
        u = f["metrics"]
        votes = [u[:, :n]]
        fees = [f["fees"][:, :n]]
        calls = [f["calls"][:, :n]]
        block = [old.index("all|" + f"{r:g}") for r in RATIOS]
        vprev = (u[:, block], f["fees"][:, block], f["calls"][:, block])
    exact = shared_results(stage, x.full)
    centre = policy.readout if policy.readout.startswith("center") else "center12"
    choices = list(dict.fromkeys(["bayes", "tree", "paid", centre, policy.readout]))
    for sorter in ("original", "prior", "tree"):
        prob = stage.bids(sorter, policy.law)
        sort = np.lexsort((x.ids, -prob), axis=1)
        position = np.argsort(sort, axis=1)
        for k in range(33):
            visible = position < k
            ranks = np.stack(
                [order(stage, x.full, visible, m, exact, policy.law) for m in choices], axis=1
            )
            for m in choices:
                keys.append(f"single_{sorter}_{m}_{k}")
            votes.append(g.evaluate(ranks))
            fees.append(np.repeat((visible * x.bcost).sum(1)[:, None], len(choices), axis=1))
            calls.append(np.full((len(sort), len(choices)), k))
    return keys, votes, fees, calls, vprev


def run_task(x, g, net, selectors):
    start = clock()
    stage = net.stage(x.ids, x.positions, x.bcost)
    main = selectors["gradient"]
    a = clock()
    tags, grades, fees, calls, prev = prior_controls(stage, x, g, main)
    controls = len(tags)
    b = clock()
    for r in RATIOS:
        tags.append(f"titles|{r:g}")
    for source, item in zip([grades, fees, calls], prev, strict=True):
        source.append(item)
    logs = []
    pricing = []
    answers = {}
    cache = {}
    for role, offer in selectors.items():
        t0 = clock()
        key = (offer.law, "spot" if offer.name == "unmoved" else offer.name)
        if key not in cache:
            cache[key] = stage.bids(key[1], key[0])
        t1 = clock()
        for ratio in RATIOS:
            spec = (offer, ratio)
            if spec not in answers:
                paid, reply, hits = buy(stage, offer, ratio, lambda mask: x.full[mask], cache[key])
                if not np.array_equal(np.isfinite(reply), paid):
                    raise AssertionError("Unpaid response")
                ranks = stage.order(reply, paid, offer.law, offer.readout)
                value = g.evaluate(ranks[:, None, :])
                answers[spec] = (value, (paid * stage.fee).sum(-1), paid.sum(-1), hits, paid)
            grade, cost, number, work, mask = answers[spec]
            grades.append(grade)
            fees.append(cost[:, None])
            calls.append(number[:, None])
            tags.append(f"{role}|{ratio:g}")
            cap = invoice(stage.fee, ratio)
            for sl, w in zip(blocks(len(mask)), cap, strict=True):
                bill = cost[sl].sum()
                left = w - bill
                if bill > w:
                    raise ValueError("Overrun")
                if np.any((stage.fee[sl] <= left) & ~mask[sl]):
                    raise ValueError("Stranded affordable candidate")
                logs.append(
                    dict(
                        task=x.name,
                        role=role,
                        ratio=ratio,
                        offset=sl.start,
                        n=sl.stop - sl.start,
                        calls=number[sl].sum(),
                        paid=bill,
                        budget=w,
                        slack=left,
                        no_reads=int((number[sl] == 0).sum()),
                        deep=int((number[sl] >= 16).sum()),
                        beyond8=int(mask[sl, 8:].sum()),
                        beyond16=int(mask[sl, 16:].sum()),
                        free_top=int((~mask[sl, 0]).sum()),
                        max_calls=number[sl].max(),
                    )
                )
        pricing.append(
            dict(
                task=x.name,
                policy=role,
                rule=offer.encode(),
                prior_s=a - start,
                static_s=b - a,
                offer_s=t1 - t0,
                decisions_s=clock() - t1,
            )
        )
    v, c, w = [np.concatenate(col, axis=1) for col in (grades, calls, fees)]
    assert v.shape == (len(x.ids), len(tags), len(NAMES)) and c.shape == w.shape == v.shape[:2]
    assert (
        np.isfinite(v).all()
        and len(set(tags)) == len(tags)
        and (v >= 0).all()
        and (v <= 1.0000001).all()
    )
    np.savez_compressed(
        store(x.name, "access"),
        ndcg=v[..., 0],
        calls=c.astype("i"),
        tokens=w.astype("i"),
        keys=tags,
        nfixed=controls,
    )
    stats = []
    for group, use in [
        ("all", np.ones(len(x.ids), bool)),
        ("late", g.late),
        ("missing", g.recall == 0),
    ]:
        if not use.any():
            continue
        vals = v[use].mean(0)
        counts = c[use].mean(0)
        prices = w[use].mean(0)
        for i, k in enumerate(tags):
            stats.append(
                dict(
                    task=x.name,
                    subset=group,
                    method=k,
                    fixed=i < controls,
                    n=int(use.sum()),
                    calls=counts[i],
                    tokens=prices[i],
                    **dict(zip(NAMES, vals[i], strict=True)),
                )
            )
    print(x.name, controls, len(tags) - controls, len(logs), round(clock() - start, 2), flush=True)
    return stats, logs, pricing


def load():
    specs = json.loads((DEST / "methods.json").read_bytes())
    return Access.load(DEST), {k: Policy.parse(v) for k, v in specs.items()}


def run():
    net, roles = load()
    rows = []
    logs = []
    prices = []
    for name in TEST:
        x = Input.read(name)
        g = Grade.read(x, release_test=True)
        a, b, c = run_task(x, g, net, roles)
        rows.extend(a)
        logs.extend(b)
        prices.extend(c)
    write("access_tasks", rows)
    write("access_queues", logs)
    write("access_timing", prices)
    df = pd.DataFrame(rows)
    out = []
    cols = ["calls", "tokens", *NAMES]
    for (group, name), v in df.groupby(["subset", "method"]):
        for avg, weights in [("macro", None), ("pooled", v.n)]:
            use = np.average(v[cols], axis=0, weights=weights)
            out.append(
                dict(
                    subset=group,
                    method=name,
                    average=avg,
                    tasks=len(v),
                    n=v.n.sum(),
                    **dict(zip(cols, use, strict=True)),
                )
            )
    write("access", out)


if __name__ == "__main__":
    run()
