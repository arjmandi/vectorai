"""Learn the option value of review on eight development books only."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import OUT
from src.race_review import update
from src.reading_budget import log_wait
from src.review_policy import AFFORD, NAMES, Models, allocate_group
from src.review_policy import Panel as Inputs
from src.review_spend import BLOCK, DEPTH
from src.review_value import expected, law

from .common import write
from .completion_fit import Reader
from .hop_data import titles
from .race_data import HOME
from .race_merge import PLAN, TRIALS, forecast, integral, read_scores, revision
from .race_panel import Panel, display

POLICY = OUT / "race-purchase.json"


def bundle(j, plan):
    d = Panel(j)
    _, tokens = read_scores(plan["name"], d)
    with np.load(forecast(plan["name"], j)) as f:
        responses = dict(f)
    base = d.prior.astype("d") + (integral(j) if plan["corrected"] else 0.0)
    posterior = [base]
    for width in DEPTH[1:]:
        delta = revision(responses, width, plan["rule"])
        posterior.append(update(base, d.sel[:, :width], delta, plan["strength"]))
    return d, tokens, posterior


def examples(d, plan, tokens, posterior, teacher=None):
    if len(posterior) != len(DEPTH):
        raise ValueError("Check number of decisions")
    # Price before seeing any paid answers. At the second stage, offer only
    # the eight known updates to an active example.
    order = d.sel
    features = Inputs(
        posterior[0], d.cost, order, tokens, np.array([len(q.split()) for q in d.x["questions"]])
    )
    x, simple = features.inputs(0)
    paid = np.take_along_axis(posterior[2], order[:, :8], axis=1)
    y, next_simple = features.inputs(2, paid)
    outcomes = dict(x0=x, x2=y, simple0=simple, simple2=next_simple, fees=features.fee)
    threshold = log_wait(d.cost, 1024.0) * plan["price"]
    show = {
        mode: np.stack([display(z - threshold, d.cost, mode) for z in posterior], axis=1)
        for mode in TRIALS
    }
    # These are observed rewards only, for training, grading or hindsight bounds.
    gains = []
    for mode in TRIALS:
        group = []
        for i in range(len(DEPTH)):
            z = d.values(show[mode][:, i], mode)
            group.append((z["complete"] + 0.5 * z["fraction"]).mean(1))
        gains.append(np.stack(group, axis=1))
    outcomes["hard"] = np.mean(gains, axis=0) * d.meta.aligned[:, None]
    if teacher is not None:
        if d.j not in titles("val"):
            raise ValueError("Cannot fit to a held-out title")
        ids, data, *_ = teacher.inputs(d.j)
        if not np.array_equal(ids, d.ids):
            raise ValueError("Teacher and reader disagree on source addresses")
        prior = law(posterior[-1], teacher.counts(data))
        rewards = []
        for mode in TRIALS:
            p, f = expected(prior, show[mode])
            rewards.append((p + 0.5 * f).mean(-1))
        outcomes["soft"] = np.mean(rewards, axis=0)
    return outcomes, show


def decisions(out, net, names):
    for k in names:
        if k == "oracle":
            yield k, (out["hard"], None)
            continue
        a, kind = k.rsplit("-", 1)
        p = net.response(a, 0, out["x0"], out["simple0"])
        second = net.response(a, 2, out["x2"], out["simple2"]) if kind == "two" else None
        yield k, (p, second)


def buy(fee, values, second, divisor):
    log = []
    chosen = []
    first = []
    for i in range(0, len(fee), BLOCK):
        t = slice(i, i + BLOCK)

        def read(index, block=t):
            return second[block][index]

        cap = int(fee[t, -1].sum() // divisor)
        before = clock()
        a, b, info = allocate_group(fee[t], values[t], cap, read if second is not None else None)
        chosen.extend(b.tolist())
        first.extend(a.tolist())
        log.append(dict(start=i, **info, seconds=clock() - before, full=fee[t, -1].sum()))
    return np.array(chosen), np.array(first), log


def fit(smoke=False):
    if smoke:
        plan = dict(name="fixture", price=1.0)
    else:
        plan = json.loads(PLAN.read_bytes())["selected"]
    teacher = Reader("full")
    bank = {}
    for j in titles("val")[:3] if smoke else titles("val"):
        if smoke:
            d = Panel(j)
            base = d.prior.astype("d")
            tokens = np.random.default_rng(j).integers(50, 385, size=d.sel.shape)
            posterior = [base]
            for w in DEPTH[1:]:
                posterior.append(
                    update(
                        base, d.sel[:, :w], np.random.default_rng(j + int(w)).normal(size=(d.n, w))
                    )
                )
        else:
            d, tokens, posterior = bundle(j, plan)
        t = clock()
        out, shows = examples(d, plan, tokens, posterior, teacher)
        i = d.subsets["primary"]
        bank[j] = (d, out, shows, i)
        print(j, d.n, round(clock() - t, 3), flush=True)
    names = [f"{label}-{kind}" for label in NAMES for kind in ("one", "two")]
    report = []
    fits = []
    records = []
    for fold in [0] if smoke else [0, 1, 2, 3, -1]:
        t = clock()
        inputs = [
            {name: v[m] for name, v in x.items()}
            for book, (_, x, _, m) in bank.items()
            if book % 4 != fold
        ]
        net = Models().fit(inputs, HOME if fold == -1 else None)
        fits.append(dict(fold=fold, n=sum(len(b["hard"]) for b in inputs), seconds=clock() - t))
        if fold == -1:
            check = Models.load(HOME)
            z = inputs[0]
            for k in NAMES:
                for s in (0, 2):
                    a = z["x" + str(s)]
                    b = z["simple" + str(s)]
                    np.testing.assert_allclose(
                        check.response(k, s, a, b), net.response(k, s, a, b), rtol=0, atol=1.0e-7
                    )
            continue
        for j, (d, out, show, mask) in bank.items():
            if j % 4 != fold:
                continue
            hard, soft = out["hard"][mask], out["soft"][mask]
            for name, (value, second) in decisions(out, net, names + ["oracle"]):
                for part, v in ((0, value), (2, second)):
                    if v is None or name == "oracle":
                        continue
                    a = (v[mask] - v[mask, part : part + 1])[:, part + 1 :]
                    b = (hard - hard[:, part : part + 1])[:, part + 1 :]
                    c = (soft - soft[:, part : part + 1])[:, part + 1 :]
                    records.append(
                        dict(
                            book=j,
                            name=name,
                            stage=part,
                            n=mask.sum(),
                            predicted=a.mean(),
                            actual=b.mean(),
                            teacher=c.mean(),
                            teacher_var=c.var(),
                            actual_var=b.var(),
                            error=((a - b) ** 2).mean(),
                            soft_error=((c - b) ** 2).mean(),
                            no_change=(b**2).mean(),
                        )
                    )
                for divisor in AFFORD:
                    p, _, log = buy(out["fees"], value, second, divisor)
                    for mode in TRIALS:
                        z = d.values(show[mode][np.arange(d.n), p], mode)
                        all_, part = z["complete"][mask].mean(), z["fraction"][mask].mean()
                        report.append(
                            dict(
                                book=j,
                                name=name,
                                mode=mode,
                                n=mask.sum(),
                                divisor=divisor,
                                complete=all_,
                                fraction=part,
                                reward=all_ + 0.5 * part,
                                queries=len(p),
                                tokens=sum(r["tokens"] for r in log),
                                fee=out["fees"][:, -1].sum(),
                            )
                        )
        print(fold, len(report), flush=True)
    if smoke:
        assert len(report) == (len(names) + 1) * 8
        return
    frame = pd.DataFrame(report)
    group = frame.groupby("name", as_index=False).agg(
        complete=("complete", "mean"),
        fraction=("fraction", "mean"),
        reward=("reward", "mean"),
        spend=("tokens", "sum"),
        n=("queries", "sum"),
    )
    group = group.sort_values(["reward", "spend", "name"], ascending=[False, True, True])
    valid = group[group.name != "oracle"]

    def pick(pattern):
        return valid[valid.name.str.contains(pattern, regex=True)].iloc[0]["name"]

    settings = {
        "selected": pick(".*"),
        "simple": pick("^mean_|^uncertain"),
        "learned": pick("^ridge_|^tree_"),
        "soft": pick("_distribution"),
        "hard": pick("_annotation"),
        "blend": pick("_blend"),
        "one": pick("-one"),
        "two": pick("-two"),
    }
    write("race_purchase_fit", fits)
    write("race_purchase_validation", report)
    write("race_purchase_validation_mean", group.to_dict("records"))
    write("race_purchase_error", records)
    POLICY.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    print(settings, flush=True)
    print(group.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["smoke", "fit"])
    fit(p.parse_args().task == "smoke")
