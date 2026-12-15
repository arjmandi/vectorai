"""Fit calibration on development titles only and freeze the two reviewer choices."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.data import OUT, RESULTS
from src.fragment_rank import marks
from src.race_review import NAMES, VIEWS, Adjust, Linear, features, regress, select, update
from src.reading_budget import log_wait

from .common import write
from .hop_data import titles
from .race_calibrate import pred
from .race_data import BASE, HOME, Volume, gold
from .race_panel import Panel
from .race_scores import OPTIONS, path

PLAN = OUT / "race-readers.json"
MAIN = (16, 32, 64, 96)
FAMILIES = ("released", "direct", "survival")
TRIALS = ("single", "nested")


def weights(name, fold):
    tag = HOME / f"adjust-{name}-{fold}"
    return tag.with_suffix(".npz"), tag.with_suffix(".cbm")


def forecast(name, j):
    return HOME / f"updates-{name}-{j}.npz"


def read_scores(name, v):
    with np.load(path(name, v.j)) as f:
        assert np.array_equal(f["ids"], v.selected)
        z, t = f["values"], f["tokens"]
    if not (z.shape == t.shape == v.sel.shape and np.isfinite(z).all() and (t > 0).all()):
        raise ValueError("Missing scores")
    return z, t


def access(v, width, z, t):
    views = select(v.sel, width)
    k, y, c = (np.take_along_axis(a, views, 1) for a in (v.sel, z, t))
    return k, y, c


def examples(v, z, t):
    if v.j not in titles("val"):
        raise ValueError("Calibration reserved for development")
    loc, hit, _ = marks(gold(v.j), v.ids)
    a = v.prior[loc]
    w = v.words[v.ids[loc]]
    for size in VIEWS:
        k, y, _ = access(v, size, z, t)
        k = k[loc]
        x = features(a, w, k, y[loc])
        target = np.take_along_axis(hit, k, axis=1)
        off = np.take_along_axis(a, k, axis=1)
        weight = np.full(target.size, 96.0 / (len(VIEWS) * target.shape[1]))
        yield x.reshape(-1, x.shape[-1]), off.ravel(), target.ravel(), weight


def stack(values):
    return tuple(np.concatenate(v) for v in zip(*values, strict=True))


def fit(data, name, fold, report, smoke=False):
    a = time.perf_counter()
    group = [j for j in data if j % 4 != fold]
    if not set(group) <= set(titles("val")):
        raise ValueError("Calibration split")
    x, off, y, w = stack([data[j] for j in group])
    b = time.perf_counter()
    ridge = regress(x, off, y, w)
    c = time.perf_counter()
    tree = CatBoostClassifier(
        iterations=(6 if smoke else 116),
        depth=5,
        learning_rate=0.087,
        border_count=64,
        random_seed=4961,
        loss_function="Logloss",
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=6.0,
    )
    tree.fit(Pool(x, label=y.astype("i"), weight=w, baseline=off, thread_count=2))
    stop = time.perf_counter()
    net = Adjust(ridge, tree)
    if not smoke:
        p, q = weights(name, fold)
        ridge.dump(p)
        tree.save_model(str(q))
        check = restore(name, fold)
        for rule in NAMES:
            assert np.allclose(
                net.change(x[:107], rule), check.change(x[:107], rule), atol=1.0e-6, rtol=0.0
            )
    report.append(
        dict(
            name=name,
            fold=fold,
            books="-".join(map(str, group)),
            columns=x.shape[1],
            rows=len(x),
            positives=y.sum(),
            weight=w.sum(),
            setup=b - a,
            ridge=c - b,
            tree=stop - c,
        )
    )
    print(name, fold, len(x), round(c - b, 3), round(stop - c, 3), flush=True)
    return net


def restore(name, fold=-1, rule="blend"):
    p, q = weights(name, fold)
    if rule not in NAMES:
        raise ValueError(rule)
    return Adjust(
        Linear.load(p) if rule != "tree" else None,
        CatBoostClassifier().load_model(str(q)) if rule != "linear" else None,
    )


def apply(v, z, t, net, name, save=True):
    answers = {}
    for width in VIEWS:
        k, y, _ = access(v, width, z, t)
        x = features(v.prior, v.words[v.ids], k, y)
        for rule in ("linear", "tree"):
            values = net.change(x, rule)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite adjustment")
            answers[f"{rule}_{width}"] = values
    if save:
        np.savez(forecast(name, v.j), **answers)
    return answers


def calibration(name, smoke=False):
    data = {}
    panels = {}
    for j in titles("val")[:3] if smoke else titles("val"):
        v = Volume(j)
        if smoke:
            with np.load(BASE / f"ettin-{j}.npz") as f:
                # A shallow integration fixture only. Never written as a score.
                z = np.take_along_axis(f["scores"], v.sel % 32, 1).astype("d")
                t = np.take_along_axis(f["tokens"], v.sel % 32, 1)
        else:
            z, t = read_scores(name, v)
        panels[j] = v, z, t
        data[j] = stack(examples(v, z, t))
    logs = []
    for f in (0, -1) if smoke else (0, 1, 2, 3, -1):
        net = fit(data, name, f, logs, smoke)
        for j, (v, z, t) in panels.items():
            if j % 4 == f:
                apply(v, z, t, net, name, not smoke)
    if not smoke:
        write("race_merge_" + name, logs)


def integral(j):
    return np.load(pred("integral", 7, j)).astype("d")


def revision(values, width, rule):
    x = values[f"linear_{width}"]
    y = values[f"tree_{width}"]
    if rule == "linear":
        return x
    if rule == "tree":
        return y
    if rule != "blend":
        raise ValueError("Unknown combination")
    return 0.5 * (x + y)


def options(name, v, answers, width):
    k = np.take_along_axis(v.sel, select(v.sel, width), 1)
    cost = log_wait(v.cost, 1024.0)
    field = integral(v.j)
    for rule in NAMES:
        change = revision(answers, width, rule)
        for extended in (False, True):
            base = v.prior.astype("d") + (field if extended else 0.0)
            for strength in (0.5, 1.0):
                raw = update(base, k, change, strength)
                for price in (0.5, 1.0, 1.5):
                    spec = dict(
                        name=name, rule=rule, corrected=extended, strength=strength, price=price
                    )
                    yield spec, raw - price * cost


def evaluate(name):
    values = []
    for j in titles("val"):
        v = Panel(j)
        with np.load(forecast(name, j)) as f:
            answers = dict(f)
        for width in MAIN:
            for spec, priority in options(name, v, answers, width):
                for mode in TRIALS:
                    values.append(dict(width=width, **spec, **v.development(priority, mode)))
        print(name, j, len(values), flush=True)
    keys = ["name", "rule", "corrected", "strength", "price"]
    cols = ["complete", "fraction", "reward", "words"]
    a = pd.DataFrame(values)
    agg = a.groupby(keys + ["width", "mode"], as_index=False)[cols].mean()
    write("race_merge_validation_" + name, agg.to_dict("records"))
    return agg


def selection():
    keys = ["name", "rule", "corrected", "strength", "price"]
    cols = ["complete", "fraction", "reward", "words"]
    a = pd.concat(
        [pd.read_csv(RESULTS / ("race_merge_validation_" + name + ".csv")) for name in OPTIONS]
    )
    assert len(a) == len(OPTIONS) * 36 * len(MAIN) * 2
    agg = a.groupby(keys, as_index=False)[cols].mean()
    agg["changes"] = agg.corrected.astype(int) + (agg.rule == "blend").astype(int)
    agg = agg.sort_values(
        ["reward", "changes", "name", "rule", "strength", "price"],
        ascending=[False, True, True, True, True, True],
    )
    wrap = {"selected": agg[keys].to_dict("records")[0]}
    for f in FAMILIES:
        options = agg[agg.name.str.startswith(f + "-")]
        wrap[f] = options[keys].to_dict("records")[0]
    write("race_merge_validation", agg.to_dict("records"))
    PLAN.write_text(json.dumps(wrap, sort_keys=True, indent=2) + "\n")
    print(wrap, flush=True)
    print(agg.drop_duplicates("name").round(5).to_string(index=False), flush=True)


def test():
    plan = json.loads(PLAN.read_bytes())
    for f in FAMILIES:
        name = plan[f]["name"]
        net = restore(name)
        for j in titles("test"):
            v = Volume(j)
            z, t = read_scores(name, v)
            apply(v, z, t, net, name)
        print(name, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("task", choices=["smoke", "fit", "select", "test"])
    args.add_argument("--models", nargs="+", choices=OPTIONS, default=OPTIONS)
    a = args.parse_args()
    if a.task == "smoke":
        calibration("fixture", True)
    elif a.task == "fit":
        for name in a.models:
            calibration(name)
            evaluate(name)
    elif a.task == "select":
        selection()
    else:
        test()
