"""Freeze the same book addresses for every subsequent resolution. No evaluation labels."""

import sys
from time import perf_counter as clock

import numpy as np

from src.bearings_bank import address_path, ask_path, read_doc, source_ptr
from src.data import ROOT
from src.rays_data import FOLDER, archive, source
from src.response_audit import (
    BOOKS,
    CONTROLS,
    HOME,
    SOURCES,
    WRITE,
    address,
    check,
    pool,
    responses,
    stamp,
)
from src.tangent_data import load
from src.tulip import digest
from src.velocity_store import check_seals

from .novel_control_place import words_for
from .response_io import emit, rows, save, tables


def documents(b):
    tracks = {r["name"]: r for r in rows("bearings_sources_test")}
    for file in (
        address_path(b, "q"),
        address_path(b, "v"),
        address_path(b, "hidden"),
        address_path(b, "ids"),
        archive(b, "means"),
        ask_path(b),
        source(b),
    ):
        row = tracks[str(file.relative_to(ROOT.parent))]
        check(file.stat().st_size == int(row["bytes"]) and digest(file) == row["sha256"], file)
    pin = {r["name"]: r["sha256"] for r in rows("rays_inputs")}
    check(digest(archive(b, "queries")) == pin[archive(b, "queries").name])
    with np.load(ask_path(b), allow_pickle=False) as z:
        ask = {k: z[k] for k in ("q", "ptr", "hidden", "v")}
    with np.load(archive(b, "queries"), allow_pickle=False) as z:
        check(all(np.array_equal(ask[k], z[k]) for k in ("q", "ptr")))
    ptr = source_ptr(b)
    words = words_for(b)
    check(words.dtype == np.int32 and (words > 0).all() and len(words) + 1 == len(ptr))
    check(ptr[-1] == len(read_doc(b, "ids")) and np.all(np.diff(ptr) > 0))
    check(
        ask["ptr"][0] == 0 and ask["ptr"][-1] == len(ask["q"]) and np.all(np.diff(ask["ptr"]) > 0)
    )
    return ask, words, ptr


def memory(heads):
    return {k: np.stack([getattr(m, k) for m in heads]) for k in ("k", "b", "v")}


def package(name, x, rot):
    return {name + "_packed": address(x, rot), name + "_means": x.astype("f")}


def execute(b, table, act):
    start = clock()
    ask, words, ptr = documents(b)
    checked = clock()
    elapsed = []
    hashes = []
    ledger = []

    def ship(label, arrays):
        target = HOME / f"{b}_{label}.npz"
        save(target, arrays, act)
        hashes.append(
            dict(
                book=b,
                label=label,
                bytes=sum(a.nbytes for a in arrays.values()),
                disk=target.stat().st_size,
                sha=digest(target),
                data=stamp(arrays),
            )
        )

    if act != "pilot":
        ship("ask", ask)
        ship("lengths", dict(words=words))
    rot = table["rotation"]
    elapsed.append(
        dict(book=b, part="inputs", read_s=checked - start, eval_s=0.0, archive_s=clock() - checked)
    )
    for label in CONTROLS:
        begin = clock()
        x = read_doc(b, label)
        check(len(x) == ptr[-1])
        read = clock()
        a = pool(x, ptr)
        out = package(label, a, rot)
        stop = clock()
        if act != "pilot":
            ship(label + "_packed", dict(code=out[label + "_packed"]))
            ship(label + "_means", dict(value=out[label + "_means"]))
        elapsed.append(
            dict(
                book=b,
                part=label,
                read_s=read - begin,
                eval_s=stop - read,
                archive_s=clock() - stop,
            )
        )
    begin = clock()
    data = [load(FOLDER / f"fit-{b}-{i:02d}.npz") for i in range(12)]
    q = read_doc(b, "q")
    read = clock()
    elapsed.append(dict(book=b, part="all_fits", read_s=read - begin, eval_s=0.0, archive_s=0.0))
    for label in SOURCES:
        selected = [d[label] for d in data]
        coeff = memory(selected)
        check(sum(v.nbytes for v in coeff.values()) == 399360)
        begin = clock()
        cropped = ptr[:7] if act == "pilot" else ptr
        result = responses(q[: cropped[-1]], cropped, selected, table, WRITE)
        plain = {k: package(k, v, rot) for k, v in result.means.items()}
        stop = clock()
        if act != "pilot":
            ship(label, coeff)
            for k, arrays in plain.items():
                ship(label + "_" + k + "_packed", dict(code=arrays[k + "_packed"]))
                ship(label + "_" + k + "_means", dict(value=arrays[k + "_means"]))
        last = clock()
        yy = np.stack([a[k + "_packed"] for k, a in plain.items()])
        changed = yy[0] != yy[1]
        stat = result.sums["draw33"]
        ledger.append(
            dict(
                book=b,
                writer=label,
                positions=int(cropped[-1]),
                paragraphs=len(cropped) - 1,
                requests=len(ask["ptr"]) - 1,
                query_tokens=len(ask["q"]),
                gaps=result.cells,
                capped=result.high,
                max_gap=result.largest,
                energy=stat[0],
                change2=stat[1],
                variation=stat[2],
                prob2=stat[3],
                changed_bytes=int(changed.sum()),
                changed_rows=int(changed.any(axis=1).sum()),
                fixed_bytes=399360,
                address_bytes=len(words) * 192,
                length_bytes=words.nbytes,
                tag=result.tag,
            )
        )
        elapsed.append(
            dict(book=b, part=label, read_s=0.0, eval_s=stop - begin, archive_s=last - stop)
        )
        print(act, b, label, cropped[-1], len(changed), round(last - begin, 3), flush=True)
    check(act == "pilot" or len(hashes) == 28)
    return hashes, ledger, elapsed


def run(act):
    check(act in ("pilot", "export", "verify"))
    check_seals(
        "RESPONSE-AUDIT-PLAN",
        "RESPONSE-WRITE-PLAN",
        "RESPONSE-AUDIT-CORE",
        "RESPONSE-AUDIT-TABLES",
        "BEARINGS-RANKS",
        "RAYS-READY",
        "RAYS-INPUTS",
        "NOVEL-CONTROLS-INPUTS",
    )
    if act != "pilot":
        check_seals("RESPONSE-WRITE-CODE")
    if act == "verify":
        check_seals("RESPONSE-WRITTEN")
    table = tables()
    files, work, cost = [], [], []
    for b in BOOKS:
        f, w, c = execute(b, table, act)
        files.extend(f)
        work.extend(w)
        cost.extend(c)
    if act == "pilot":
        return
    check(
        sum(r["positions"] for r in work) == 4 * 537196
        and sum(r["requests"] for r in work) == 4 * 406
    )
    check(
        sum(r["paragraphs"] for r in work) == 4 * 9058
        and sum(r["query_tokens"] for r in work) == 4 * 10912
    )
    emit("files", files, act)
    emit("write", work, act)
    emit("write_time_" + act, cost, "export")


if __name__ == "__main__":
    run(sys.argv[1])
