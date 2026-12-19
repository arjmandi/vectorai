"""Calibrate and replay simultaneous stopping on two frozen numerical targets."""

import csv
import math
import sys
import time

import numpy as np

from src.bearings import rank
from src.edge_data import digest
from src.last import CUTS, LEVELS, RULES, Route, extend, quantile
from src.vertex_data import FOLDER, RESULTS, N, earlier, load, ptr, titles
from src.vertex_study import folder, pack, read_csv, shared, verify

from .common import write
from .vertices_read import evaluate

TARGETS = ("rate12", "reference")
PLACE = FOLDER / "last"
CASES = tuple((a, rule) for a in LEVELS for rule in RULES)
LAYOUT = {
    "last": (3,),
    "critical": (len(RULES), 3),
    "depth": (len(CASES), 3),
    "calls": (len(CASES), 3),
    "work": (len(CASES), 3),
    "rounds": (len(CASES), 3),
    "support": (len(CASES), sum(CUTS)),
    "kept": (len(CASES), 32),
    "drop": (len(CASES), 2),
    "move": (len(CASES), 2),
    "truth": (32,),
    "initial": (32,),
    "minimum": (3,),
    "shape": (2,),
}


def lookup(b, split, label):
    frozen = next(r for r in read_csv(split + "_seals") if int(r["book"]) == b)
    if digest(folder(b) / "sealed.json") != frozen["seal"]:
        raise ValueError("Changed book")
    row = next(r for r in read_csv(split + "_records") if int(r["book"]) == b and r["key"] == label)
    if (
        row["fit"] != "gradient"
        or float(row["ridge"]) != 1.5
        or int(row["probes"]) != 256
        or row["group"] not in ("word", "rate12")
    ):
        raise ValueError("Unexpected calibration recipe")
    path = pack(b, row["sha256"])
    if digest(path) != row["sha256"]:
        raise ValueError("Record changed")
    return path, bytes.fromhex(frozen["source"])


def books(split):
    if split == "val":
        verify("VERTICES-CHOICES.sha256")
    elif split == "test":
        verify("VERTICES-TEST-READ.sha256")
    else:
        raise ValueError("Check evaluation stage")
    verify(f"VERTICES-{split.upper()}-READY.sha256")
    a = shared()[0]
    for b in titles(split):
        q = load(b, "ask")
        base = "word_gradient_1" if split == "val" else "word"
        p, sha = lookup(b, split, base)
        top, original = lookup(b, split, "rate12")
        if sha != original:
            raise ValueError("Incompatible volumes")
        cheap = evaluate(p.read_bytes(), a, sha, q, "word").value
        rich = evaluate(top.read_bytes(), a, sha, q, "rate12").value
        with np.load(earlier(b), allow_pickle=False) as old:
            reference = old["scores"].astype(float) / N
        previous = folder(b) / "orders.npz"
        receipt = next(r for r in read_csv(split + "_ranks") if int(r["book"]) == b)
        if digest(previous) != receipt["orders"]:
            raise ValueError("Wrong rankings")
        with np.load(previous, allow_pickle=False) as d:
            for k, v in ((base, cheap), ("rate12", rich), ("reference", reference)):
                np.testing.assert_array_equal(rank(v), d[k])
        yield b, cheap, rich, reference, np.diff(ptr(b))


def prices(needs):
    if needs.ndim != 3 or needs.shape[1:] != (len(RULES), 3):
        raise ValueError("Check calibration cases")
    joint = needs.max(axis=-1)
    return {(a, r): quantile(joint[:, RULES.index(r)], a) for a, r in CASES}


def calibrate():
    now = time.perf_counter()
    parts = {name: [] for name in TARGETS}
    for b, cheap, rich, ref, _lengths in books("val"):
        for name, f in zip(TARGETS, (rich, ref), strict=True):
            z = np.stack([Route(c, y).needs() for c, y in zip(cheap, f, strict=True)])
            parts[name].append(z)
        print("calibrate", b, len(cheap), round(time.perf_counter() - now, 3), flush=True)
    records = []
    for name in TARGETS:
        needs = np.concatenate(parts[name])
        if len(needs) != 749:
            raise ValueError("Wrong number of questions")
        for (a, rule), t in prices(needs).items():
            joint = needs[:, RULES.index(rule)].max(axis=1)
            covered = int(np.sum(joint <= t))
            if not math.isfinite(t) or covered < math.ceil(len(joint) * (1 - a)):
                raise ArithmeticError("Unexpected calibration coverage")
            records.append(
                dict(target=name, alpha=a, rule=rule, price=t, n=len(needs), covered=covered)
            )
            if a == 0.05:
                print(records[-1], flush=True)
    write("last_prices", records)


def load_prices():
    verify("LAST-PRICES.sha256", ("results/last_prices.csv",))
    with (RESULTS / "last_prices.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = {name: {} for name in TARGETS}
    for r in rows:
        out[r["target"]][float(r["alpha"]), r["rule"]] = float(r["price"])
    if len(rows) != len(CASES) * len(TARGETS) or any(set(out[key]) != set(CASES) for key in out):
        raise ValueError("Incomplete price table")
    return out


def evaluate_routes(cheap, fine, lengths, price):
    table = {}
    n, g = cheap.shape
    for name, shape in LAYOUT.items():
        dtype = float if name in ("critical", "shape") else "i"
        table[name] = np.zeros((n, *shape), dtype)
    for i, (c, x) in enumerate(zip(cheap, fine, strict=True)):
        route = Route(c, x)
        need = route.needs()
        prefix = np.r_[0, np.cumsum(lengths[route.order])]
        table["shape"][i] = (route.scale, route.shift)
        table["last"][i] = [route.last[k] for k in CUTS]
        table["truth"][i] = route.true
        table["initial"][i] = route.order[:32]
        table["critical"][i] = need
        table["minimum"][i] = prefix[table["last"][i]]
        for j, (alpha, rule) in enumerate(CASES):
            t = price[alpha, rule]
            raw = ()
            retained = ()
            views = []
            prev = ()
            stages = 0
            depth = 0
            for u, k in enumerate(CUTS):
                visit = route.walk(k, rule, t)
                m = visit.depth
                ok = visit.order == route.true[:k]
                if ok != (need[RULES.index(rule), u] <= t) or m < depth or m > g or visit.calls > m:
                    raise ArithmeticError("Coverage or prefix violation")
                table["depth"][i, j, u] = m
                table["work"][i, j, u] = prefix[m]
                table["calls"][i, j, u] = visit.calls
                if u:
                    table["drop"][i, j, u - 1] = len(set(prev) - set(visit.order))
                    table["move"][i, j, u - 1] = int(visit.order[: len(prev)] != prev)
                if m > depth:
                    stages += 1
                table["rounds"][i, j, u] = stages
                retained = extend(retained, visit.order)
                prev = visit.order
                raw += visit.order
                views.append(retained)
                depth = m
            if np.max(need[RULES.index(rule)]) <= t and (
                retained != route.true or any(v != route.true[: len(v)] for v in views)
            ):
                raise ArithmeticError("A correct level was lost")
            table["support"][i, j] = raw
            table["kept"][i, j] = retained
    return table


def replay():
    verify("LAST-PROGRAM.sha256")
    price = load_prices()
    PLACE.mkdir(exist_ok=True, parents=True)
    entries = []
    start = time.perf_counter()
    for b, c, r, y, lengths in books("test"):
        for name, v in zip(TARGETS, (r, y), strict=True):
            t = time.perf_counter()
            data = evaluate_routes(c, v, lengths, price[name])
            namefile = PLACE / f"{name}-{b}.npz"
            np.savez_compressed(namefile, **data)
            entries.append(
                dict(
                    book=b,
                    target=name,
                    n=len(c),
                    groups=len(lengths),
                    positions=int(lengths.sum()),
                    seconds=time.perf_counter() - t,
                    sha256=digest(namefile),
                )
            )
            print(name, b, len(c), round(time.perf_counter() - start, 2), flush=True)
    write("last_ranks", entries)


if __name__ == "__main__":
    {"val": calibrate, "test": replay}[sys.argv[1]]()
