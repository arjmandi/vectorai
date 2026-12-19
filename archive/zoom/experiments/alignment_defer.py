"""Deferred projection timing. All competing choices use the identical fine-grid score."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.alignment_basis import Dictionary, Reader
from src.alignment_graph import endpoints
from src.data import OUT, RESULTS

from .alignment_clock import KEYS, split
from .alignment_data import parts
from .alignment_graph import aux, base, read_case
from .alignment_select import PICK, design
from .common import write
from .ladder_data import VALID
from .scidata import load

METHODS = {"dense": (32, False, False), "shared": (32, False, True)}
for step in (4, 8, 16):
    METHODS["paired" + str(step)] = (step, False, True)
    METHODS["single" + str(step)] = (step, True, True)
FROZEN = OUT / "alignment-defer.json"


def codes(data, selector):
    a, t = endpoints(data)
    shape = data["area5"].shape
    cache = {}
    values = []
    for mode, heat in KEYS[selector]:
        if mode not in cache:
            cache[mode] = (
                np.full(shape, 1.0 / shape[2])
                if mode == "prior"
                else np.mean([data[mode + str(i)] for i in (5, 12, 22)], axis=0, dtype="d")
            )
        z = cache[mode]
        if mode != "prior":
            p = z.clip(min=1.0e-14) ** (1 / heat)
            p /= p.sum(2, keepdims=True)
        else:
            p = z
        values.append(p * a[:, :, None])
    return np.stack(values, 1).transpose(2, 1, 0, 3), t


def compressed(library, g, n, payload, selector, values, spec):
    if selector == "pure":
        outside = [np.zeros(m) for m in g.paths.size]
        weights = np.zeros((1, 3, 6))
        weights[:, :, 5] = 1.0
    else:
        outside, weights = split(spec, values)
    law, size = codes(payload, selector)
    return Reader.prepare(library, g, law, weights, outside, [2.0 / x for x in g.lengths(n, size)])


def measure(phase, repeats):
    start = clock()
    cfg = json.loads(PICK.read_bytes())
    basis = base()
    t = clock()
    dictionary = Dictionary.from_basis(basis, [4, 8, 16])
    plan = clock() - t
    choices = (
        {k: list(METHODS) for k in KEYS} if phase != "test" else json.loads(FROZEN.read_bytes())
    )
    out = []
    for part in parts() if phase == "test" else VALID:
        reader = aux(part)
        for i, row in enumerate(load(part)):
            g, n, values = read_case(part, i, row["id"])
            payload = reader(i, row["id"])
            rng = np.random.default_rng(i + 503177)
            for selector in ("selected", "pure"):
                target = cfg["selected"]
                reference = values["area_32"] if selector == "pure" else design(values, target)
                expected = g.paths.best(reference)
                t = clock()
                parser = compressed(dictionary, g, n, payload, selector, values, target)
                setup = clock() - t
                if i == 0:
                    parser.run()
                names = choices[selector]
                elapsed = {m: [] for m in names}
                audit = {}
                for _ in range(repeats):
                    for m in rng.permutation(names):
                        t = clock()
                        result = parser.run(*METHODS[m])
                        elapsed[m].append(clock() - t)
                        audit[m] = result
                for m, x in audit.items():
                    w = x.pop("path")
                    v = x.pop("visits")
                    gap = g.paths.value(reference, expected) - g.paths.value(reference, w)
                    if abs(gap) > 1.0e-10:
                        raise ArithmeticError((selector, part, i, m, expected, w, gap))
                    out.append(
                        dict(
                            part=part,
                            index=i,
                            selector=selector,
                            method=m,
                            views=sum(g.paths.size),
                            paths=g.paths.count,
                            keep=sum(v[-3:]),
                            changed=int(w != expected),
                            gap=gap,
                            seconds=np.median(elapsed[m]),
                            setup=setup,
                            dictionary=plan,
                            bytes=dictionary.bytes,
                            **x,
                        )
                    )
            if i % 48 == 0:
                print(part, i, len(out), round(clock() - start, 2), flush=True)
            if phase == "pilot" and i == 23:
                write("alignment_defer_" + phase, out)
                return
        write("alignment_defer_" + phase, out)


def summarize(phase):
    name = "alignment_defer_" + phase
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
            s = min([m for m in score if m.startswith("paired")], key=score.get)
            t = min([m for m in score if m.startswith("single")], key=score.get)
            good = sorted([s, t], key=score.get)
            keep[kind] = ["dense", "shared", *good]
        random = np.random.default_rng(636319)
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
                    bytes=b.bytes.iloc[0],
                    dense_speed=d.seconds.sum() / b.seconds.sum(),
                    shared_speed=comp.seconds.sum() / b.seconds.sum(),
                    low=x[0],
                    high=x[1],
                    all_speed=(comp.setup + comp.seconds).sum() / (b.setup + b.seconds).sum(),
                    edges=b.edges.sum() / d.edges.sum(),
                    edge_count=b.edges.sum(),
                    cells=b.formed.sum() / d.formed.sum(),
                    full=b.full.sum() / d.full.sum(),
                    sites=b.final.sum() / d.final.sum(),
                    visits=b.keep.sum() / d.keep.sum(),
                )
            )
    write(name + "_summary", out)
    if phase == "val":
        FROZEN.write_text(json.dumps(keep, indent=2, sort_keys=True) + "\n")
    for e in out:
        print(
            e["selector"],
            e["method"],
            round(e["seconds"], 5),
            round(e["shared_speed"], 2),
            round(e["full"], 2),
            round(e["cells"], 2),
            e["changed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot", "val", "test"])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        measure(a.phase, a.repeats)
    summarize(a.phase)
