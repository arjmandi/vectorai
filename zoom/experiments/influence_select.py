"""Grouped out-of-fold menus and corrections for subsequently frozen decisions."""

import time
from dataclasses import asdict

import numpy as np

from src.influence_grade import PLANS, choose, grade, menu
from src.race_review import NAMES, features, update
from src.role_grade import PRIMARY, average
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_fit import predict, restore
from .influence_panel import extract, matrix, read_panel
from .influence_read import DEPTHS, obtain, paid
from .race_panel import display
from .role_panel import get, labels


def correction(adj, trees, t, review, panel, d):
    sub = paid(review, d)
    sel, z = sub["k"], sub["z"]
    s, cost = t[PRIMARY], t["words"]
    x = features(s, cost, sel, z)
    answer = {}
    for name in NAMES:
        change = adj.change(x, name)
        answer["paid", name] = update(np.zeros_like(s), sel, change)
    for name, model in trees.items():
        design = matrix(panel, d, name)
        diff = predict(model, design)
        answer[name, "tree"] = diff.reshape(s.shape)
    if not all(v.shape == s.shape and np.isfinite(v).all() for v in answer.values()):
        raise ValueError("Check numerical corrections")
    return answer


def compute(data, observed):
    if PLANS != DEPTHS:
        raise ValueError("Changed prefix menu")
    held = {i: restore(i) for i in range(4)}
    table = {}
    t = time.perf_counter()
    for b in titles("val"):
        adj, trees = held[b % 4]
        want = data["title"] == b
        inp = extract(data, want)
        v = extract(observed, want)
        with read_panel(b) as f:
            panel = dict(f)
        for depth in DEPTHS:
            changes = correction(adj, trees, inp, v, panel, depth)
            for k, change in changes.items():
                key = (*k, depth)
                if key not in table:
                    table[key] = np.full_like(data[PRIMARY], np.nan)
                table[key][want] = change
        del panel
        print("held out", b, len(table), round(time.perf_counter() - t, 3), flush=True)
    if not all(np.isfinite(v).all() for v in table.values()):
        raise ValueError("Missing validation")
    return table


def main():
    for item in (
        "INFLUENCE-FIT",
        "INFLUENCE-SAMPLES",
        "INFLUENCE-LEARN",
        "INFLUENCE-MODELS",
        "INFLUENCE-SELECTION",
    ):
        verify(item + ".sha256")
    data = get("val")
    observed = obtain("val", data)
    changes = compute(data, observed)
    meta = labels(data, "val")
    use = meta.populations()["primary"]
    cost = data["words"]
    fees = {d: paid(observed, d)["price"].sum(1).mean() for d in DEPTHS}
    tab = []
    started = time.perf_counter()
    for cfg in menu():
        delta = changes[cfg.method, cfg.version, cfg.depth]
        raw = cfg.priority(data[PRIMARY], cost, delta)
        view = display(raw, cost, "single")
        grades = grade(view, cost, meta.hits, meta.count, "single")
        value = {k: float(average(t[:, 0], meta.title, use)) for k, t in grades.items()}
        tab.append(
            dict(
                **asdict(cfg),
                **value,
                reward=value["complete"] + 0.5 * value["fraction"],
                tokens=fees[cfg.depth],
            )
        )
        if len(tab) % 84 == 0:
            print("evaluated", len(tab), round(time.perf_counter() - started, 3), flush=True)
    winners = choose(tab)
    for v in winners:
        if v["peak"] or v["depth"] == 64:
            print(
                v["method"],
                v["depth"],
                v["version"],
                v["gain"],
                v["price"],
                round(v["complete"], 4),
                round(v["fraction"], 4),
                flush=True,
            )
    write("influence_menu", tab)
    write("influence_selected", winners)


if __name__ == "__main__":
    main()
