"""Time the last decision on identical candidate menus and compare real decisions."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.alignment_graph import endpoints, estimates
from src.alignment_screen import Screen
from src.data import OUT, RESULTS

from .alignment_data import parts
from .alignment_graph import aux, base, fixed_split, read_case
from .alignment_select import PICK, design
from .common import write
from .ladder_data import VALID
from .scidata import load

MAPS = (("prior", 1), ("area", 1), ("change", 1), ("area", 0.35), ("change", 0.35))
CLOCK = OUT / "alignment-clock.json"
KEYS = {"selected": MAPS, "pure": (("area", 1),)}
METHODS = {"dense": (32, "dense", True, False), "shared": (32, "dense", True, True)}
for method in ("interpolate", "overlap"):
    for r in (4, 8, 16):
        for jump in [True, False] if r < 16 else [True]:
            METHODS[method + str(r) + ("_once" if jump else "")] = (r, method, jump, True)


def split(spec, values):
    active = list(spec["inputs"])
    direct = np.array(spec["coef"])
    weights = np.zeros((len(MAPS), 3, 6))
    for j, (mode, heat) in enumerate(MAPS):
        for h in range(6):
            if heat != 1 and h < 5:
                continue
            key = f"{mode}_{1 << h}" if heat == 1 else f"{mode}_temp_{heat:g}"
            if key in active:
                i = active.index(key)
                weights[j, :, h] = direct[:, i]
                direct[:, i] = 0
    outside = design(values, dict(inputs=active, coef=direct))
    return outside, weights


def convert(g, n, data, shape, selector, values, spec):
    if selector == "pure":
        outside = [np.zeros(m) for m in g.paths.size]
        weights = np.zeros((1, 3, 6))
        weights[:, :, 5] = 1.0
    else:
        outside, weights = split(spec, values)
    a, size = endpoints(data)
    ratio = [2.0 / k for k in g.lengths(n, size)]
    tables = []
    for mode, heat in KEYS[selector]:
        tables.append(estimates(shape, data, mode, heat) * a.T[:, :, None, None])
    return Screen.from_graph(g, tables, weights, outside, ratio)


def direct(g, n, data, shape, spec, values):
    # Rebuild just the interval terms used by the direct predictor.
    choices = dict(values)
    a, t = endpoints(data)
    for mode in ("area", "change"):
        tab = estimates(shape, data, mode) * a.T[:, :, None, None]
        for rule in ("unit", "length", "estimated"):
            scores = fixed_split(g, tab, a, n, rule)
            choices[f"{mode}_fix_{rule}"] = g.times(n, t, scores)
    return g.paths.best(design(choices, spec))


def routes(group, part, i, rows, options, shape, config, repeats):
    start = clock()
    g, n, values = read_case(part, i, rows[i]["id"])
    payload = group(i, rows[i]["id"])
    saved = clock() - start
    direct_cost = {}
    for method in ("direct", "cal_direct", "selected"):
        t = clock()
        pick = g.paths.best(design(values, config[method]))
        direct_cost[method + "_cached"] = clock() - t
        if method == "direct":
            t = clock()
            other = direct(g, n, payload, shape, config[method], values)
            direct_cost["direct_full"] = clock() - t
            if other != pick:
                raise ArithmeticError("Direct score restoration failed")
    rng = np.random.default_rng(i + 674)
    for selector in ("selected", "pure"):
        target = config["selected"]
        reference = values["area_32"] if selector == "pure" else design(values, target)
        expected = g.paths.best(reference)
        t = clock()
        screen = convert(g, n, payload, shape, selector, values, target)
        setup = clock() - t
        if i == 0:
            screen.verify().run()
        names = options[selector]
        elapsed = {m: [] for m in names}
        audit = {}
        for _ in range(repeats):
            for m in rng.permutation(names):
                t = clock()
                result = screen.run(*METHODS[m])
                elapsed[m].append(clock() - t)
                audit[m] = result
        for m, x in audit.items():
            w = x.pop("path")
            v = x.pop("visits")
            gap = g.paths.value(reference, expected) - g.paths.value(reference, w)
            if abs(gap) > 1.0e-10:
                raise ArithmeticError((selector, part, i, m, expected, w, gap))
            yield dict(
                part=part,
                index=i,
                selector=selector,
                method=m,
                views=sum(g.paths.size),
                paths=g.paths.count,
                final=sum(v[-3:]),
                changed=int(w != expected),
                gap=gap,
                seconds=np.median(elapsed[m]),
                setup=setup,
                input=saved,
                **direct_cost,
                **x,
            )


def measure(phase, repeats):
    cfg = json.loads(PICK.read_bytes())
    shape = base()
    start = clock()
    choices = {k: list(METHODS) for k in KEYS} if phase != "test" else json.loads(CLOCK.read_text())
    out = []
    for part in parts() if phase == "test" else VALID:
        read = aux(part)
        rows = load(part)
        for i in range(len(rows)):
            out.extend(routes(read, part, i, rows, choices, shape, cfg, repeats))
            if i % 48 == 0:
                print(part, i, len(out), round(clock() - start, 2), flush=True)
            if phase == "pilot" and i == 11:
                write("alignment_clock_" + phase, out)
                return
        write("alignment_clock_" + phase, out)


def summarize(phase):
    name = "alignment_clock_" + phase
    table = pd.read_csv(RESULTS / (name + ".csv"))
    out = []
    keep = {}
    for kind, a in table.groupby("selector"):
        order = a.pivot(index=["part", "index"], columns="method", values="seconds")
        d = a[a.method == "dense"].sort_values(["part", "index"])
        comp = a[a.method == "shared"].sort_values(["part", "index"])
        assert len(d) == len(comp) == len(order)
        score = order.sum().to_dict()
        if phase != "test":
            s = min([m for m in score if m.startswith("interpolate")], key=score.get)
            t = min([m for m in score if m.startswith("overlap")], key=score.get)
            keep[kind] = ["dense", "shared", s, t]
        random = np.random.default_rng(35319)
        masks = random.multinomial(len(d), np.ones(len(d)) / len(d), 5000).astype("f")
        den = masks @ comp.seconds.values
        for m, b in a.groupby("method"):
            b = b.sort_values(["part", "index"])
            w = den / (masks @ b.seconds.values)
            x = np.quantile(w, [0.025, 0.975])
            out.append(
                dict(
                    selector=kind,
                    method=m,
                    n=len(b),
                    changed=b.changed.sum(),
                    gap=b.gap.abs().max(),
                    avg=b.seconds.mean(),
                    seconds=b.seconds.sum(),
                    setup=b.setup.sum(),
                    io=b.input.sum(),
                    dense_speed=d.seconds.sum() / b.seconds.sum(),
                    shared_speed=comp.seconds.sum() / b.seconds.sum(),
                    low=x[0],
                    high=x[1],
                    all_speed=(comp.setup + comp.seconds).sum() / (b.setup + b.seconds).sum(),
                    edges=b.edges.sum() / d.edges.sum(),
                    edge_count=b.edges.sum(),
                    cells=b.cells.sum(),
                    work=b.work.sum() / d.work.sum(),
                    shared=b.shared.sum(),
                    visits=b.final.sum() / d.final.sum(),
                    direct=b.direct_full.sum(),
                    cached=b.direct_cached.sum(),
                    cal_direct=b.cal_direct_cached.sum(),
                )
            )
    write(name + "_summary", out)
    if phase == "val":
        CLOCK.write_text(json.dumps(keep, indent=2, sort_keys=True) + "\n")
    for e in out:
        print(
            e["selector"],
            e["method"],
            round(e["seconds"], 5),
            round(e["shared_speed"], 2),
            round(e["work"], 2),
            round(e["edges"], 2),
            e["changed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot", "val", "test"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        measure(a.phase, a.repeats)
    summarize(a.phase)
