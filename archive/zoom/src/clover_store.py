"""Store the learned maps and individual predictions privately, with public hashes."""

import csv
from dataclasses import asdict

import numpy as np

from .clover import SIZES, Policy, bundle
from .guten import check
from .lilac import SPLITS
from .tulip import ROOT, digest, save
from .velocity_store import check_seals

HOME = ROOT / "tmp" / "clover"
NAME = "clover_"


def records(key):
    with (ROOT / "results" / (NAME + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(key, rows, export=True):
    if export:
        with (ROOT / "results" / (NAME + key + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for a, b in zip(records(key), rows, strict=True):
        check(a.keys() == b.keys())
        for k, v in b.items():
            check(
                a[k] == str(v)
                or (
                    isinstance(v, (float, np.floating))
                    and np.isclose(float(a[k]), v, rtol=1e-10, atol=1e-10)
                ),
                k,
            )


def load(model, part):
    check_seals(
        "CLOVER-PLAN", "CLOVER-CORE", "CLOVER-STORE", "LILAC-INPUTS", model.upper() + "-FIT-PLAN"
    )
    if model == "bluebell":
        check_seals("BLUEBELL-" + part.upper() + "-READ", "BLUEBELL-READ-CODE")
        with (ROOT / "results" / ("bluebell_" + part + "_read.csv")).open() as f:
            chunks = list(csv.DictReader(f))

        def pieces():
            start = 0
            for r in chunks:
                check(r["part"] == part and int(r["start"]) == start)
                f = ROOT / "tmp" / "bluebell" / (part + "-" + str(start) + ".npz")
                check(digest(f) == r["sha"])
                with np.load(f) as z:
                    data = dict(z)
                check(
                    len(data["lookup"]) == int(r["questions"])
                    and len(data["logp"]) == int(r["distinct"])
                )
                yield data
                start += int(r["questions"])

        d = bundle(model, pieces())
    else:
        check(model == "daisy")
        from .daisy_read import observations

        d = observations(part)
    check(len(d.lookup) == SPLITS[part][0])
    with (ROOT / "results" / "bluebell_views.csv").open() as f:
        v = [t for t in csv.DictReader(f) if t["part"] == part]
    check(tuple(int(t["width"]) for t in v) == SIZES)
    check(np.array_equal(d.words.sum(0), [int(t["words"]) for t in v]))
    check(np.array_equal((d.words == 0).sum(0), [int(t["blank"]) for t in v]))
    return d


def fitted(model, j):
    return HOME / (model + "-fit-" + str(j) + ".npz")


def predictions(model, part):
    return HOME / (model + "-" + part + "-votes.npz")


def announce(model, part, methods, y):
    check(y.shape == (SPLITS[part][0], 4, len(methods)) and y.min() >= 0 and y.max() < 3)
    check(len({t.name for t in methods}) == len(methods))
    file = predictions(model, part)
    sha = save(file, dict(choices=y))
    rows = [dict(part=part, index=j, **asdict(t), n=len(y), sha=sha) for j, t in enumerate(methods)]
    write(model + "_" + part + "_votes", rows)
    return rows


def reopen(model, part):
    rows = records(model + "_" + part + "_votes")
    methods = [
        Policy(
            **{
                k: int(r[k]) if k in ("paid", "prior", "graph", "setting") else r[k]
                for k in Policy.__dataclass_fields__
            }
        )
        for r in rows
    ]
    file = predictions(model, part)
    check({t.model for t in methods} == {model} and {r["part"] for r in rows} == {part})
    check(
        len(set(t.name for t in methods)) == len(methods)
        and {r["sha"] for r in rows} == {digest(file)}
    )
    with np.load(file) as z:
        y = z["choices"]
    check(y.shape == (SPLITS[part][0], 4, len(methods)) and y.min() >= 0 and y.max() < 3)
    return methods, y
