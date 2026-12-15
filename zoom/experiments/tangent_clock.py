"""Whole-head timing from original and compact key/value arrays, with warm and cold costs."""

import csv
import hashlib
import sys
import time
from collections import defaultdict

import numpy as np
import torch

from src.data import RESULTS
from src.tangent import response
from src.tangent_clock import Service, crossover
from src.tangent_data import BOOKS, DIMS, HEADS, PREVIOUS, WIDTH, head, original, projection
from src.tangent_grid import solution

from .common import write
from .tangent_grade import readers

GRID = "field128_steps32"
REFERENCE = "full"


def unique(book, n):
    x = projection(book, "q")
    rng = np.random.default_rng(5199 + BOOKS.index(book))
    order = rng.permutation(len(x))
    seen = set()
    ids = []
    for i in order:
        fingerprint = x[i].tobytes()
        if fingerprint not in seen:
            seen.add(fingerprint)
            ids.append(i)
        if len(ids) == n:
            break
    if len(ids) != n:
        raise ValueError("Too few distinct inputs")
    values = np.ascontiguousarray(x[ids], dtype="f")
    if len(np.unique(values, axis=0)) != n:
        raise ValueError("Duplicate numerical probes")
    return torch.from_numpy(values), hashlib.sha256(
        np.asarray(ids, dtype="<u4").tobytes()
    ).hexdigest()


def cost(book):
    # Conservative attribution. Charge each arm all construction in its feature family.
    recorded = defaultdict(float)
    with (RESULTS / "tangent_timing.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["book"] == book and r["stage"] == "total":
                recorded[r["size"]] += float(r["seconds"])
    with (RESULTS / "tangent_pins.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["book"] == book:
                recorded["pins"] += float(r["seconds"])
    with (PREVIOUS / "results" / "all_heads.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["book"] == book and r["query"] == "questions":
                recorded["prior"] += sum(float(r[k]) for k in ("labels_s", "partition_s", "fit_s"))
    return recorded


def charge(key, times):
    if key == REFERENCE:
        return 0.0
    if key == GRID:
        return times["128"]
    if key.startswith(("pins", "positive")):
        return times["pins"]
    if key == "prior512":
        return times["prior"]
    return times[key[-3:]]


def check(key, memories, service, test):
    rows = []
    for j, m in enumerate(memories):
        q = head(test.numpy(), j).astype(float)
        if key == GRID:
            dot = q @ m.k.T / np.sqrt(WIDTH)
            gap = dot.max(axis=1, keepdims=True) - dot
            p, _ = solution(gap, m.b, 32)
            y = p @ m.v
        else:
            y = response(q, m).y
        rows.append(y)
    truth = np.hstack(rows)
    est = service(test).numpy()
    if not np.isfinite(est).all():
        raise ValueError(f"{key} gave nonfinite output")
    return np.max(np.abs(truth - est)), np.linalg.norm(truth - est) / np.linalg.norm(truth)


def services(book, tensor, test, pilot):
    methods = defaultdict(list)
    for h in range(HEADS):
        methods[REFERENCE].append(original(book, h))
        for k, m in readers(book, h).items():
            if not pilot or k in ("direct128", "field128", "positive512", "prior512", "pins"):
                methods[k].append(m)
    methods[GRID] = methods["field128"]
    servers = {}
    details = {}
    for k, data in methods.items():
        a = time.perf_counter()
        engine = Service.build(data, original=k == REFERENCE, numeric=k == GRID)
        elapsed = time.perf_counter() - a
        peak, rms = check(k, data, engine, test)
        servers[k] = engine
        compressed = sum(m.size for m in data) if k != REFERENCE else DIMS[book] * WIDTH * HEADS * 4
        details[k] = dict(
            bytes=compressed, working=engine.size, convert=elapsed, peak=peak, validation=rms
        )
        for size in (1, 16, 256):
            engine(tensor[:size])
    return servers, details


def run(book, pilot):
    n = 256 if pilot else 10_000
    probes, ident = unique(book, n)
    servers, details = services(book, probes, probes[:: max(1, n // 5)][:5], pilot)
    sequence = list(servers)
    repeats = 2 if pilot else 7
    print("prepared", book, len(sequence), flush=True)
    records = []
    for r in range(repeats):
        start = (r * len(sequence)) // repeats
        for key in sequence[start:] + sequence[:start]:
            for count in (1, 16, 256):
                sample = probes[:count]
                clock = time.perf_counter_ns()
                out = servers[key](sample)
                elapsed = (time.perf_counter_ns() - clock) * 1e-9
                records.append(dict(book=book, rule=key, batch=count, iteration=r, seconds=elapsed))
                if not bool(torch.isfinite(out).all()):
                    raise ArithmeticError("Nonfinite readout")
                del out
    costs = cost(book)
    rows = []
    full = None
    for key in sequence:
        start = time.perf_counter_ns()
        value = servers[key](probes)
        elapsed = (time.perf_counter_ns() - start) * 1e-9
        if key == REFERENCE:
            full = value
            ref = elapsed
        if not bool(torch.isfinite(value).all()):
            raise ArithmeticError(f"Unrepresentable serving values {key}")
        diff = float(
            torch.linalg.vector_norm(value.double() - full.double())
            / torch.linalg.vector_norm(full.double())
        )
        learned = charge(key, costs)
        first = crossover(
            learned + details[key]["convert"], elapsed, details[REFERENCE]["convert"], ref, n
        )
        med = {
            f"us_{size}": 1.0e6
            * np.median([r["seconds"] for r in records if r["rule"] == key and r["batch"] == size])
            for size in (1, 16, 256)
        }
        rows.append(
            dict(
                book=book,
                rule=key,
                rows=n,
                sample=ident,
                **details[key],
                **med,
                seconds=elapsed,
                warm_ratio=ref / elapsed,
                construction=learned,
                cold=learned + details[key]["convert"] + elapsed,
                cold_ratio=(ref + details[REFERENCE]["convert"])
                / (learned + details[key]["convert"] + elapsed),
                crossover=first,
                relative=diff,
            )
        )
        if key in (REFERENCE, GRID, "field128", "direct128", "field512", "positive128"):
            print(
                book,
                key,
                round(elapsed, 5),
                round(ref / elapsed, 3),
                round(diff, 6),
                first,
                flush=True,
            )
        del value
    return rows, records


def main():
    if sys.argv[1:] not in (["pilot"], ["test"]):
        raise ValueError("Request a pilot or full timing")
    pilot = sys.argv[1] == "pilot"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows, details = [], []
    for b in BOOKS:
        tables, record = run(b, pilot)
        rows.extend(tables)
        details.extend(record)
    prefix = "tangent_pilot" if pilot else "tangent"
    write(prefix + "_clock", rows)
    write(prefix + "_blocks", details)


if __name__ == "__main__":
    main()
