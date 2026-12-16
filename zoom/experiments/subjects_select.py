"""Use eight development books for choosing the passage update. No test access."""

import time
from dataclasses import asdict
from itertools import product

import numpy as np

from src.influence_grade import grade
from src.reading_budget import log_wait
from src.role_grade import average
from src.subjects_history import TEMPERATURE, address, book
from src.subjects_policy import BETA, DEPTH, PRICE, Plan, fast, winners
from src.vertex_study import verify

from .common import write
from .race_panel import display
from .role_panel import labels
from .subjects_read import TABLES, plans, source


def evaluate(cfg, local, fee, cost, meta, keep, signal=None, check=False):
    priority = cfg.priority(local, fee, signal)
    mask = fast(priority, cost)
    if check:
        np.testing.assert_array_equal(mask, display(priority, cost, "single"))
    outcome = grade(mask, cost, meta.hits, meta.count, "single")
    stats = {k: float(average(v[:, 0], meta.title, keep)) for k, v in outcome.items()}
    return dict(**asdict(cfg), **stats, reward=stats["complete"] + 0.5 * stats["fraction"])


def main():
    for key in ("SUBJECTS-OBSERVE", "SUBJECTS-HISTORY", "SUBJECTS-SELECTION"):
        verify(key + ".sha256")
    data, panel = source("val")
    meta = labels(data, "val")
    keep = meta.populations()["primary"]
    cost = data["words"]
    fee = log_wait(cost, 1024)
    bases = {d: np.vstack([v["base" + str(d)] for v in panel.values()]) for d in DEPTH}
    original = {0: 1.0, **{d: cfg.price for d, cfg in plans().items()}}
    grid = []
    started = time.perf_counter()
    for d in DEPTH:
        for name, prices in (("original", (original[d],)), ("retuned", PRICE)):
            for price in prices:
                cfg = Plan(name, d, 0.0, 0, "none", 0.0, price)
                grid.append(evaluate(cfg, bases[d], fee, cost, meta, keep, check=True))
    logs = []
    for t in TEMPERATURE:
        estimates = {}
        for b, p in panel.items():
            forecasts, record = book(p, t, np.arange(len(p["base0"])))
            logs.append(dict(book=b, **record))
            estimates[b] = forecasts
        for table in TABLES:
            updated = {b: address(p, estimates[b], table) for b, p in panel.items()}
            for name, c in forecasts:
                delta = np.vstack([u[name, c] for u in updated.values()])
                for d, beta, price in product(DEPTH, BETA, PRICE):
                    cfg = Plan(name, d, t, c, table, beta, price)
                    grid.append(
                        evaluate(cfg, bases[d], fee, cost, meta, keep, delta, len(grid) % 97 == 0)
                    )
            print(t, table, len(grid), round(time.perf_counter() - started, 3), flush=True)
    opt = winners(grid)
    if len(grid) != 4695 or len(opt) != 42:
        raise ArithmeticError("Incomplete menu")
    for r in opt:
        if r["depth"] == 64:
            print(
                r["method"],
                r["temperature"],
                r["beta"],
                r["price"],
                r["table"],
                round(r["complete"], 5),
                round(r["fraction"], 5),
            )
    write("subjects_val_filter", logs)
    write("subjects_menu", grid)
    write("subjects_selected", opt)


if __name__ == "__main__":
    main()
