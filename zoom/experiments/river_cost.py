"""Measure where a ready-service saving pays back after writing the book."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.rapid_service import BM, DIRECT, FULL
from src.rapid_service import VARIABLE as OTHER
from src.river import LOCAL, STATIC, VARIABLE, Plan
from src.river_service import LAYERS, QUICK, REPLICATE, SIMPLE
from src.vertex_data import titles
from src.vertex_study import verify

from .coincidence_fit import dest
from .common import write
from .rapid_cost import VOLUMES, models, sources
from .river_clock import competitors, target
from .river_val import read
from .role_fit import model_file


def inventory(row, p, original, hw, fits):
    if not isinstance(p, (Plan, str)):
        w, o, wire, active = sources(row, p, original)
        model, start = models(hw, p, fits)
        return w, o, wire, active, model, start
    simple = p in QUICK
    trees = []
    ordinary = p in (REPLICATE, SIMPLE)
    if simple:
        mode = ""
        trees.append(p.split("_")[0])
    elif isinstance(p, Plan):
        mode = "" if p == STATIC else "faces"
        if p != LOCAL:
            trees.append("refit")
        if mode:
            trees.append("faces_local")
    elif p in LAYERS:
        mode = p.split("_")[0]
        trees.append(p)
    elif p in (SIMPLE, REPLICATE):
        mode = "" if p == SIMPLE else "faces"
        trees.append("refit" if p == SIMPLE else "faces_local")
    else:
        raise ValueError("Check model inventory")
    w = float(row["first_stage"])
    wire = int(row["first_bytes"])
    if trees[0] != "direct":
        wire += int(row["pair_bytes"])
        w += float(row["pairs"])
    size = int(hw["shared_table"])
    start = float(hw["index_s"])
    if not simple:
        start += float(hw["previous_s"])
    if not ordinary:
        start += float(hw["compile_s"])
    for tree in trees:
        if ordinary:
            path = dest("combined_" + tree) if tree in ("direct", "pairs") else model_file(tree)
            size += path.stat().st_size
        else:
            size += int(hw["forest_" + tree])
    o = 0.0
    active = wire
    if mode:
        wire += int(row[mode + "_bytes"])
        active += int(row[mode + "_active"])
        o += float(row[mode + "_expand"])
        size += int(hw["tokenizer"])
        start += float(hw["tokenize_s"])
        if mode == "original":
            w += original
            o += float(row["original_create"])
            size += int(hw["encoder"])
            start += float(hw["teacher_s"])
        else:
            w += float(row["tokenize"]) + float(row[mode + "_create"])
            size += int(hw["table"]) + int(hw[mode + "_bytes"])
            start += float(hw[mode + "_s"])
    return w, o, wire, active, size, start


def main():
    for k in ("RIVER-TEST", "RIVER-GRADE", "VERTICES-TEST_DOCS", "RAPID-TREES"):
        verify(k + ".sha256")
    _, menu, _ = competitors()
    bill = {int(r["book"]): float(r["seconds"]) for r in read("vertices_test_docs")}
    (hw,) = read("river_test_hardware")
    fits = {(r["mode"], r["layer"]): int(r["size"]) for r in read("rapid_fits")}
    parts = defaultdict(list)
    for book, raw, ref in zip(
        titles("test"), read("river_test_costs"), read("river_test_calls"), strict=True
    ):
        fn = target("test", book)
        if digest(fn) != ref["sha256"] or int(raw["book"]) != book:
            raise ValueError("Changed call data")
        with np.load(fn, allow_pickle=False) as t:
            if tuple(t["names"]) != tuple(menu):
                raise ValueError("Wrong service order")
            times = t["metrics"][..., 0] * 1.0e-9
        for j, (name, p) in enumerate(menu.items()):
            costs = inventory(raw, p, bill[book], hw, fits)
            parts[name].append(
                (*costs, int(raw["text"]), times[..., j].mean(), times[..., j].sum() / 2)
            )
    summary = []
    pre = {}
    for name in menu:
        table = np.asarray(parts[name], dtype=float)
        if np.any(np.ptp(table[:, 4:6], axis=0)):
            raise ValueError("Shared assets changed")
        writing, loading, stored, active, _, _, text, request, ready = table.sum(0)
        size, start = table[0, 4:6]
        pre[name] = (writing + loading + start, request)
        summary.append(
            dict(
                name=name,
                editions=len(table),
                writing=writing,
                loading=loading,
                startup=start,
                calls=ready,
                total=ready + pre[name][0],
                per_title=request / len(table),
                stored=int(stored),
                active=int(active),
                shared=int(size),
                text=int(text),
                payload=int(text + stored + size),
            )
        )
    write("river_test_inventory", summary)
    quality = {r["name"]: r for r in read("river_test_quality") if r["subset"] == "all"}
    good = {
        k
        for k in menu
        if all(
            float(quality[k][f]) >= float(quality[FULL.name][f]) - 0.01 for f in ("hit", "complete")
        )
    }
    fixed = [k for k in good if menu[k] not in (*VARIABLE, *OTHER)]
    if not fixed or BM.name not in menu:
        raise ValueError("Invalid baseline inventory")
    rows = []
    for q in VOLUMES:
        cost = {k: a + q * b for k, (a, b) in pre.items()}
        cheapest = min(fixed, key=lambda x: (cost[x], x))
        for name in menu:
            rows.append(
                dict(
                    name=name,
                    each=q,
                    calls=q * len(bill),
                    projected=cost[name],
                    empirical_quality=int(name in good),
                    fixed=cheapest,
                    vs_full=cost[FULL.name] / cost[name],
                    vs_original128=cost[DIRECT.name] / cost[name],
                    vs_least=cost[cheapest] / cost[name],
                )
            )
    write("river_test_volume", rows)


if __name__ == "__main__":
    main()
