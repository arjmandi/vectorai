"""Read the same 512 proposals after zero to 96 checks from a 32M reviewer."""

import argparse
import json

import numpy as np

from src.race_review import VIEWS, update
from src.reading_budget import log_wait

from .common import write
from .hop_data import titles
from .race_merge import FAMILIES, PLAN, access, forecast, integral, read_scores, revision
from .race_panel import READERS, Panel, display, reference, summarize


def priority(base, cost, k, change, plan):
    posterior = update(base, k, change, plan["strength"])
    return posterior - plan["price"] * log_wait(cost, 1024.0)


def grades(d, plan, width, bank, raw, reference_field):
    spec = plan["name"]
    vals = bank[spec]
    base = d.prior.astype("d") + (reference_field if plan["corrected"] else 0.0)
    if width == 0:
        return base - plan["price"] * log_wait(d.cost, 1024.0), np.empty((len(base), 0), "i")
    k, _, c = access(d, width, *raw[spec])
    y = revision(vals, width, plan["rule"])
    return priority(base, d.cost, k, y, plan), c


def read(d, plans):
    bank = {}
    raw = {}
    for f in FAMILIES:
        name = plans[f]["name"]
        with np.load(forecast(name, d.j)) as h:
            bank[name] = dict(h)
        raw[name] = read_scores(name, d)
    return bank, raw, integral(d.j)


def fixed(d, plans, bank, raw, field):
    # The control stripped of all updates retains the deployed price and base choice.
    for family, plan in plans.items():
        for width in (0, *VIEWS):
            a, c = grades(d, plan, width, bank, raw, field)
            yield family, width, a, c


def contrasts(mode, group, cap):
    if mode == "independent" and (group != "primary" or cap):
        return
    for family in ("selected", "direct", "survival"):
        for width in (4, 8, 16, 24, 32, 48, 64, 96, "initial"):
            if (group != "primary" or cap) and (family != "selected" or width not in (16, 32, 96)):
                continue
            for other in (
                f"{family}_0",
                f"{family}_initial",
                f"{family}_32",
                f"{family}_96",
                f"direct_{width}",
                f"released_{width}",
                f"survival_{width}",
                "prior_integral",
                "prior_selected",
                *READERS,
            ):
                yield f"{family}_{width}", other


def controls(part):
    a = reference(part, "race_correction", ["selected", "survival"]).copy()
    a["method"] = a.method.map({"selected": "prior_selected", "survival": "prior_integral"})
    return [a, reference(part)]


def run(part):
    plans = json.loads(PLAN.read_bytes())
    rows = []
    cost = []
    for j in titles(part):
        d = Panel(j)
        bank, raw, field = read(d, plans)
        for family, width, s, fee in fixed(d, plans, bank, raw, field):
            method = family + "_" + str(width)
            spec = plans[family]
            ids = np.arange(32)[None, :] if width == "initial" else d.sel[:, : int(width)]
            cost.append(
                dict(
                    book=j,
                    n=d.n,
                    method=method,
                    reviewer=spec["name"],
                    pairs=fee.size,
                    tokens=fee.sum(),
                    originally=(ids < 32).sum() if width != "initial" else int(32 * d.n),
                    capped=(fee == 384).sum(),
                )
            )
            for mode in ("single", "nested", "independent"):
                shown = display(s, d.cost, mode)
                rows.extend(d.grade(shown, mode, method))
        print(j, len(rows), flush=True)
    tag = "race_reader_" + part
    write(tag + "_work", cost)
    frame = summarize(rows, tag, contrasts, controls(part))
    for mode in ("single", "nested"):
        panel = frame[(frame["mode"] == mode) & (frame.subset == "primary") & (frame.cap == 0)]
        print(
            panel[(panel.method.str.startswith("selected_")) | (panel.method.isin(READERS))]
            .round(5)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["val", "test"])
    a = p.parse_args()
    run(a.part)
