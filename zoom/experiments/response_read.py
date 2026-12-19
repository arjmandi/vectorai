"""Question time. Open the recorded addresses and question projections, never the books."""

import os
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS, ROOT
from src.native import extension
from src.response_audit import (
    BOOKS,
    CONTROLS,
    HOME,
    SOLVERS,
    SOURCES,
    check,
    lookup_score,
    pool,
    responses,
    stamp,
    unrounded,
)
from src.response_display import arrange, bundle, methods, mode_layout
from src.tangent import Memory
from src.tulip import digest
from src.velocity_store import check_seals

from .response_io import emit, rows, save, tables


def guard():
    def audit(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(CACHE):
            check(path.is_relative_to(HOME), "unexpected local inputs", path)
        if path.is_relative_to(ROOT.parent / "bookfield"):
            check(False, "reader opened book inputs", path)
        if path.is_relative_to(RESULTS):
            check(path.name.startswith("response_"), "unexpected results", path)

    sys.addaudithook(audit)


def heads(arrays):
    check(set(arrays) == {"k", "b", "v"} and sum(a.nbytes for a in arrays.values()) == 399360)
    return [Memory(**{k: x[i] for k, x in arrays.items()}) for i in range(12)]


def fetch(b, k, inventory):
    file = HOME / f"{b}_{k}.npz"
    item = inventory[b, k]
    check(item["sha"] == digest(file) and int(item["disk"]) == file.stat().st_size)
    with np.load(file, allow_pickle=False) as z:
        a = dict(z)
    check(stamp(a) == item["data"] and sum(v.nbytes for v in a.values()) == int(item["bytes"]))
    return a


def legacy(x, y):
    def unit(a):
        u = a.astype("f")
        return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)

    return unit(x) @ unit(y).T


def one(b, inv, table, act):
    start = clock()
    book = {k: fetch(b, k, inv) for j, k in inv if j == b}
    check(len(book) == 28)
    ask = book["ask"]
    n = len(ask["ptr"]) - 1
    words = book["lengths"]["words"]
    ids = np.broadcast_to(np.arange(len(words), dtype="i"), (n, len(words))).copy()
    caps = mode_layout(n)
    rotation = table["rotation"]
    menu = methods()
    stop = clock()
    costs = [dict(book=b, part="load", seconds=stop - start)]
    q, stats = {}, []
    for name in CONTROLS:
        q[name, name] = pool(ask[name], ask["ptr"])
    for name in SOURCES:
        begin = clock()
        scanned = responses(ask["q"], ask["ptr"], heads(book[name]), table, SOLVERS)
        costs.append(dict(book=b, part=name, seconds=clock() - begin))
        for method in SOLVERS:
            q[name, method] = scanned.means[method]
            w = scanned.sums[method]
            stats.append(
                dict(
                    book=b,
                    writer=name,
                    solver=method,
                    questions=n,
                    query_tokens=len(ask["q"]),
                    cells=scanned.cells,
                    capped=scanned.high,
                    max_gap=scanned.largest,
                    energy=w[0],
                    change2=w[1],
                    variation=w[2],
                    prob2=w[3],
                    response_sha=stamp({"result": q[name, method]}),
                )
            )
        print(act, b, name, n, len(words), round(clock() - begin, 4), flush=True)
    layout = {k: [] for k in caps}
    ranks = []
    start_display = clock()
    for spec in menu:
        prefix = spec.writer if spec.writer in CONTROLS else spec.writer + "_" + spec.address
        value = q[spec.writer, spec.reader]
        if spec.format == "packed":
            x = lookup_score(value, book[prefix + "_packed"]["code"], rotation)
        else:
            matrix = book[prefix + "_means"]["value"]
            if spec.format == "legacy":
                x = legacy(value, matrix)
            else:
                x = unrounded(value, matrix.astype("d"), spec.format == "center")
        order, show = arrange(x, ids, words, caps)
        ranks.append(order)
        for k, r in show.items():
            layout[k].append(r)
    end = clock()
    forecast = bundle(menu, ranks, layout)
    costs.append(dict(book=b, part="display", seconds=end - start_display))
    dst = HOME / f"{b}_forecast.npz"
    if act != "pilot":
        save(dst, forecast, act)
    receipt = dict(
        book=b,
        questions=n,
        paragraphs=len(words),
        readers=len(menu),
        words=int(words.sum()),
        predictions=stamp(forecast),
        sha=digest(dst) if act != "pilot" else "",
    )
    costs.append(dict(book=b, part="archive", seconds=clock() - end))
    print("finished", act, b, len(menu), round(clock() - start, 3), flush=True)
    return stats, receipt, costs


def run(act):
    check(act in ("pilot", "export", "verify"))
    check_seals(
        "RESPONSE-AUDIT-PLAN",
        "RESPONSE-AUDIT-CORE",
        "RESPONSE-AUDIT-TABLES",
        "RESPONSE-WRITE-PLAN",
        "RESPONSE-WRITE-CODE",
        "RESPONSE-WRITTEN",
    )
    if act != "pilot":
        check_seals("RESPONSE-READ-CODE", "RESPONSE-REWRITE")
    if act == "verify":
        check_seals("RESPONSE-READ")
    extension("novel_control")
    guard()
    table = tables()
    inv = {(int(x["book"]), x["label"]): x for x in rows("response_files")}
    check(len(inv) == 112)
    logs, reports, times = [], [], []
    for b in BOOKS:
        info, receipt, cost = one(b, inv, table, act)
        if act == "pilot":
            return
        logs.extend(info)
        reports.append(receipt)
        times.extend(cost)
    check(len(logs) == 4 * 4 * 23 and sum(r["questions"] for r in reports) == 406)
    emit("read", logs, act)
    emit("predictions", reports, act)
    emit("read_time_" + act, times, "export")


if __name__ == "__main__":
    run(sys.argv[1])
