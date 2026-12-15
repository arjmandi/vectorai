"""Calibrate bounded rankings on development books, then measure exact early stopping."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.library_direct import Scalar, leaf_bound, mass_prefix, retrieve
from src.library_search import order, take

from .common import write
from .library_choice import CONFIG, Truth
from .library_fit import reader
from .library_report import Evaluation, prefix
from .library_route import SAVE
from .library_scores import Replay, gate, term

NAME = SAVE / "direct.json"
MASSES = (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999)
POWERS = (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2)
CAPS = (-6, -5, -4, -3, -2, -1, 0, 1, 2, 4, None)
GRADES = ("complete8", "share8", "complete32", "share32")


def rates(ids, truth):
    ok = truth.groups["primary"]
    row = {}
    for k in (8, 32):
        y = truth.share(ids[:, :k])[ok]
        row[f"complete{k}"] = np.mean(y == 1.0)
        row[f"share{k}"] = y.mean()
    row["objective"] = np.mean([row[f"complete{k}"] + 0.5 * row[f"share{k}"] for k in (8, 32)])
    return row


class Pool:
    def __init__(self, prob, lookup, sizes):
        self.p = p = prob
        self.n, self.b = p.shape
        self.sizes = sizes
        self.order = order(p)
        self.p_sorted = take(p, self.order)
        self.inv = np.argsort(self.order, 1)
        self.idx = np.stack([m[0][:, :32] for m in lookup.items], axis=1)
        self.score = np.stack([m[1][:, :32] for m in lookup.items], axis=1)
        self.costs = np.column_stack([np.zeros(self.n), sizes[self.order].cumsum(1)])

    def exact(self, spec, maximum, mass):
        x = spec.mapping(self.score) + spec.prior(self.p)[:, :, None]
        if mass is not None:
            opened = mass_prefix(self.p_sorted, mass)
            x = np.where(self.inv[:, :, None] < opened[:, None, None], x, -np.inf)
        y = x.reshape(self.n, -1)
        rank = order(y, 32)
        z = take(y, rank)
        ids = take(self.idx.reshape(self.n, -1), rank)
        if mass is None:
            ceiling = spec.ceiling(maximum) + spec.prior(self.p_sorted)
            opened = (ceiling >= z[:, 31:32]).sum(1)
        return ids, opened

    def receipt(self, opened):
        volume = self.costs[np.arange(self.n), opened]
        return dict(
            n=len(opened),
            mean=float(opened.mean()),
            visited=float(volume.mean()),
            fraction=float(volume.mean() / self.sizes.sum()),
            full=int((opened == self.b).sum()),
        )


def option(t):
    return Scalar(t["power"], t["cap"])


def inputs(part, kind, config, stress):
    model = config[config[kind]]
    lookup = Replay(part, model["mode"], stress, model["context"])
    maximum = leaf_bound(reader(model["mode"], model["context"]))
    assert all(x.max() <= maximum for _, x in lookup.items)
    return lookup, maximum


def choose():
    config = json.loads(CONFIG.read_bytes())
    truth = Truth("val")
    size, p, _ = gate("val", False)
    rows = []
    modes = {}
    for kind in ("primary", "cheap"):
        lookup, maximum = inputs("val", kind, config, False)
        pool = Pool(p, lookup, size)
        reference = config[config[kind]]

        def record(options, pool=pool, maximum=maximum, reference=reference, kind=kind):
            group = []
            for power, cap, mass in options:
                ids, opened = pool.exact(Scalar(power, cap), maximum, mass)
                h = rates(ids, truth)
                deficit = float(max(reference[k] - h[k] for k in GRADES))
                row = dict(
                    kind=kind,
                    power=power,
                    cap=cap,
                    mass=mass,
                    maximum=maximum,
                    **h,
                    **pool.receipt(opened),
                    deficit=deficit,
                    ok=deficit <= 0.005 + 1.0e-12,
                )
                group.append(row)
                rows.append(row)
            return group

        exact = record(product(POWERS, CAPS, [None]))

        def high(a):
            return max(a, key=lambda r: (r["objective"], -r["fraction"]))

        def fast(a):
            return min(
                (r for r in a if r["ok"]),
                key=lambda r: (r["fraction"], -r["objective"]),
                default=high(a),
            )

        peak = high(exact)
        rules = [(1, 0), (peak["power"], peak["cap"])]
        limited = record([(s, u, m) for s, u in dict.fromkeys(rules) for m in MASSES])
        modes[kind] = dict(
            peak=peak, efficient=fast(exact), mass=fast(limited), peak_mass=high(limited)
        )
        for name, value in modes[kind].items():
            print(
                kind,
                name,
                value["power"],
                value["cap"],
                value["mass"],
                value["ok"],
                round(value["objective"], 5),
                round(value["mean"], 3),
                flush=True,
            )
    write("library_direct_val", rows)
    NAME.write_text(json.dumps(modes, indent=2) + "\n")


def plans(kind, settings):
    return {
        "logit": dict(power=1.0, cap=None, mass=None),
        "sigmoid": dict(power=1.0, cap=0.0, mass=None),
        **settings[kind],
    }


def evaluate(part, stress):
    config = json.loads(CONFIG.read_bytes())
    settings = json.loads(NAME.read_bytes())
    size, p, _ = gate(part, stress)
    tag = "library_" + term(part, stress)
    output = Evaluation(part)
    rows = []
    for kind in ("primary", "cheap"):
        lookup, maximum = inputs(part, kind, config, stress)
        pool = Pool(p, lookup, size)
        head = "" if kind == "primary" else "cheap_"
        options = plans(kind, settings)
        for label, rule in options.items():
            name = head + label
            spec = option(rule)
            mass = rule["mass"]
            ref, opened = pool.exact(spec, maximum, mass)
            a = retrieve(p, lookup, spec, maximum, mass=mass)
            if np.any(a.ids != ref) or np.any(a.opened != opened):
                raise ArithmeticError("Direct bound and full evaluation disagree")
            output.evaluate(name, prefix(a.ids))
            rows.append(
                dict(
                    name=name,
                    power=spec.power,
                    cap=spec.limit,
                    mass=mass,
                    **pool.receipt(opened),
                    **rates(a.ids, output.book),
                )
            )
        m = settings[kind]["mass"]
        spec = option(m)
        for v in MASSES:
            ids, opened = pool.exact(spec, maximum, v)
            rows.append(
                dict(
                    name=head + "threshold",
                    power=spec.power,
                    cap=spec.limit,
                    mass=v,
                    **pool.receipt(opened),
                    **rates(ids, output.book),
                )
            )
    from .library_eval import SAVE_TEMP

    with np.load(SAVE_TEMP(tag)) as a:
        output.evaluate("count", {k: a["main" + str(k)] for k in (8, 32)})
        direct = pd.read_csv(RESULTS / (tag + "_quality.csv"))
        old = direct.query("model=='add' and group=='primary' and view=='at32'").complete.iloc[0]
        np.testing.assert_allclose(rows[0]["complete32"], old)
    output.finish(tag + "_direct", "count")
    write(tag + "_direct_cost", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["choose", "test", "val"])
    p.add_argument("--masked", action="store_true")
    args = p.parse_args()
    if args.task == "choose":
        choose()
    else:
        evaluate(args.task, args.masked)
