"""Choose completion and first-hit tradeoffs on development questions only."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.partner_basis import MODELS, probability
from src.partner_menu import CAPS, CONTROLS, Screen, rules
from src.transfer_display import NAMES, all_views

from .common import write
from .partner_fit import dataset, estimators

CHOICE = OUT / "partners.json"


def evaluate(screen, labels, mask, method):
    count = labels.sum(0)
    full = (mask | ~labels).all(1)
    first = (labels & mask[0]).any(0)
    old = (labels & screen.fixed[0]).any(0)
    paid = mask * screen.c[None, :, None]
    return dict(
        method=method,
        cases=len(count),
        views=int(full.sum()),
        small=int(full[0].sum()),
        medium=int(full[1].sum()),
        large=int(full[2].sum()),
        hits=int(first.sum()),
        lost=int((old & ~first).sum()),
        gained=int((first & ~old).sum()),
        empty=int((~mask[0].any(0)).sum()),
        two=int((count == 2).sum()),
        two_complete=int(full[:, count == 2].sum()),
        multiple=int((count > 2).sum()),
        multiple_complete=int(full[:, count > 2].sum()),
        words=int(paid.sum()),
        first_words=int(paid[0].sum()),
    )


def logscore(gold, p, laws):
    n = len(gold)
    r = int(gold.sum())
    record = dict(size=r, supported=int(2 <= r <= 4))
    if r < 2:
        raise ValueError("Unexpected single sentence")
    for name in MODELS:
        if name == "independent":
            score = np.log(p[gold]).sum() + np.log1p(-p[~gold]).sum()
        else:
            prob = probability(laws[name], n, gold)
            if prob == 0 and record["supported"]:
                raise ValueError("Missing supported set")
            score = np.log(prob) if prob else np.nan
        record[name] = score
    return record


def replay(split, options):
    net, frequency = estimators()
    docs, scores, moments, timing = [], [], [], []
    total = perf_counter()
    for i, (req, key, p, x) in enumerate(dataset(split)):
        start = perf_counter()
        count, rates = net(x)
        screen = Screen(p, req.cost)
        ready = perf_counter()
        joint, details = screen.prepare(rates, count, frequency)
        prepared = perf_counter()
        plans = dict(screen.plans(options))
        done = perf_counter()
        legacy, budget = all_views(p, req.cost, CAPS)
        if not np.array_equal(screen.bill, budget) or not np.array_equal(
            screen.fixed, legacy["fixed"]
        ):
            raise ArithmeticError("Changed original budget")
        m = key.marked(len(req.parts))
        reachable = screen.expand(np.full(len(req.questions), screen.size - 1))
        ok = (reachable | ~m).all(0)
        timing.append(
            dict(
                doc=i,
                questions=p.shape[1],
                positions=p.shape[0],
                alphabet=screen.m,
                reachable=ok.sum(),
                fallback=bool(screen.overflow),
                lost_references=(m & ~reachable).sum(),
                original=budget.sum(),
                model=ready - start,
                law=prepared - ready,
                solve=done - prepared,
                policies=len(options),
            )
        )
        for name, mask in (legacy | plans).items():
            docs.append(dict(doc=i, **evaluate(screen, m, mask, name)))
        for j, law in enumerate(joint):
            scores.append(
                dict(doc=i, question=j, reachable=bool(ok[j]), **logscore(m[:, j], p[:, j], law))
            )
        for j, r, error, turns, kl in details:
            moments.append(dict(doc=i, question=j, size=r, error=error, sweeps=turns, kl=kl))
        if i % 10 == 0:
            print(split, i, round(perf_counter() - total, 3), flush=True)
    records = pd.DataFrame(docs)
    table = records.drop(columns=["doc"]).groupby("method").sum()
    earlier = pd.read_csv(RESULTS / f"checklist_multirc_{split}_scores.csv")
    earlier = earlier.query("panel=='official' and widths=='multirc' and model=='both'").set_index(
        "rule"
    )
    for rule in NAMES:
        for new, old in zip(
            ["cases", "views", "hits", "empty", "words"],
            ["questions", "views", "hits", "empty", "total_words"],
            strict=True,
        ):
            if earlier.loc[rule, old] != table.loc[rule, new]:
                raise ArithmeticError("Original result changed")
    table["coverage"] = table.views / (table.cases * 3)
    table["hit"] = table.hits / table.cases
    table["two_rate"] = table.two_complete / (3 * table.two)
    table["many_rate"] = table.multiple_complete / (3 * table.multiple)
    for k, data in (
        ("schedule", docs),
        ("likelihood", scores),
        ("balance", moments),
        ("time", timing),
    ):
        write(f"partners_{k}_{split}", data)
    table.to_csv(RESULTS / f"partners_scores_{split}.csv")
    return table, records, pd.DataFrame(scores)


def choose(table, options):
    fixed = table.loc["fixed"]

    def key(name):
        x = table.loc[name]
        extra = max(0, x["empty"] - fixed["empty"])
        deficit = max(0, fixed.hits - x.hits)
        u = options[name]
        return (int(extra + deficit), -int(x.views), -int(x.hits), u.bonus, u.floor, name)

    best = {
        model: min((k for k, u in options.items() if u.law == model), key=key) for model in MODELS
    }
    main = options[best["flow"]]
    return {
        "selected": best,
        "other": min([best[c] for c in CONTROLS], key=key),
        "aligned": f"matched_{main.floor}_{main.bonus}",
        "deficit": {k: key(name)[0] for k, name in best.items()},
    }


def run():
    options = rules()
    table, _, _ = replay("val", options)
    selected = choose(table, options)
    text = json.dumps(selected, indent=2, sort_keys=True) + "\n"
    if CHOICE.exists() and CHOICE.read_text() != text:
        raise ArithmeticError("Different development choice")
    CHOICE.write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    run()
