"""Resident arrays and workloads. Initial and fresh costs are never interchanged."""

import csv
from collections import defaultdict

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.rapid import ENCODERS
from src.rapid_service import BM, DIMS, DIRECT, FULL, NAMES, OPTIONS
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .rapid_fit import rows
from .rapid_training import HOME

VOLUMES = (1, 10, 100, 1000, 10000, 100000)


def sources(row, p, original):
    def f(k):
        return float(row[k])

    def b(k):
        return int(row[k])

    side = p.mode
    tokens = f("tokenize") if side != "bm" and (side != "original" or p.layer != "plain") else 0
    write_s = tokens
    read_s = 0
    num = 0
    active = 0
    if p.rule != "full":
        rich = side == "lex" or p.layer not in ("bm", "plain")
        kind = "lexical" if rich else "simple"
        write_s += f(kind)
        num += b(kind + "_bytes")
        active += num
    if side in ENCODERS:
        calc = f(side + "_create")
        if side == "original":
            write_s += original
            read_s += calc
        else:
            write_s += calc
        read_s += f(side + "_expand")
        num += b(side + "_bytes")
        active += b(side + "_active")
    return write_s, read_s, num, active


def models(hw, p, trees):
    def f(k):
        return float(hw[k])

    def b(k):
        return int(hw[k])

    size = 0
    start = 0
    if p != BM:
        size += b("tokenizer")
        start += f("tokenize_s")
    if p.mode in ENCODERS:
        if p.mode == "original":
            start += f("teacher_s")
            size += b("encoder")
        else:
            start += f(p.mode + "_s")
            size += b("table") + b(p.mode + "_bytes")
    if p.layer not in ("bm", "plain"):
        start += f("trees_s")
        size += trees[p.mode, p.layer]
    if p.rule in ("mass", "prior"):
        size += trees["lex", "lex"]
    return size, start


def main():
    for k in ("RAPID-TEST", "RAPID-TREES", "RAPID-BILL", "RAPID-CHOICE", "VERTICES-TEST_DOCS"):
        verify(k + ".sha256")
    with (RESULTS / "vertices_test_docs.csv").open(newline="") as stream:
        bill = {int(r["book"]): float(r["seconds"]) for r in csv.DictReader(stream)}
    if set(bill) != set(titles("test")):
        raise ValueError("Check original writing ledger")
    (hw,) = rows("test_hardware")
    trees = {(r["mode"], r["layer"]): int(r["size"]) for r in rows("fits")}
    parts = defaultdict(list)
    for book, raw, ref in zip(titles("test"), rows("test_costs"), rows("test_calls"), strict=True):
        file = HOME / "calls" / f"test-{book}.npz"
        if digest(file) != ref["sha256"] or int(raw["book"]) != book:
            raise ValueError("Wrong service outputs")
        with np.load(file, allow_pickle=False) as t:
            if tuple(t["names"]) != NAMES or tuple(t["columns"]) != DIMS:
                raise ValueError("Changed cost channels")
            times = t["metrics"][..., 0] * 1.0e-9
        if times.shape != (2, int(ref["n"]), len(OPTIONS)):
            raise ValueError("Incorrect request count")
        for j, p in enumerate(OPTIONS):
            prep = sources(raw, p, bill[book])
            parts[p].append(
                (*prep, int(raw["text"]), times[:, :, j].mean(), times[:, :, j].sum() / 2)
            )
    inventory = []
    workload = []
    precomp = {}
    for p in OPTIONS:
        vals = np.asarray(parts[p], dtype=float)
        write_s, open_s, wire, active, text, request, measured = vals.sum(axis=0)
        model, start = models(hw, p, trees)
        machine = write_s + open_s + start
        precomp[p] = (machine, request)
        inventory.append(
            dict(
                name=p.name,
                editions=len(vals),
                writing=write_s,
                loading=open_s,
                startup=start,
                measured_calls=measured,
                measured_total=measured + machine,
                per_title=request / len(vals),
                stored=int(wire),
                active=int(active),
                shared=model,
                text=int(text),
                stored_total=int(wire + model + text),
            )
        )
    quality = {r["name"]: r for r in rows("test_quality") if r["subset"] == "all"}

    def acceptable(p):
        return all(
            float(quality[p.name][k]) >= float(quality[FULL.name][k]) - 0.01
            for k in ("hit", "complete")
        )

    for v in VOLUMES:
        cost = {p: a + b * v for p, (a, b) in precomp.items()}
        cheapest = min(
            (p for p in OPTIONS if p.rule in ("full", "fixed", "prior") and acceptable(p)),
            key=lambda p: cost[p],
        )
        for p in OPTIONS:
            workload.append(
                dict(
                    name=p.name,
                    each=v,
                    calls=v * len(bill),
                    projected=cost[p],
                    empirical_quality=int(acceptable(p)),
                    fixed=cheapest.name,
                    vs_full=cost[FULL] / cost[p],
                    vs_original128=cost[DIRECT] / cost[p],
                    vs_least=cost[cheapest] / cost[p],
                )
            )
    write("rapid_test_inventory", inventory)
    write("rapid_test_volume", workload)


if __name__ == "__main__":
    main()
