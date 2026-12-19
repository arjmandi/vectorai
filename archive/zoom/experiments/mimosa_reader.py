"""Estimate the reader-to-field maps from fitting books only. Reconstruct in separate processes."""

import sys

import numpy as np

from src.guten import check
from src.mimosa_reader import accumulate, model, probe, project
from src.mimosa_teach import DEPTHS, WIDTH, P, beta_file, combine, stats_file, store_file
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .mimosa_inputs import reopen
from .mimosa_teach import fitting, labels_for, lock

STAGES = ("probe", "moments", "compress", "train", "val", "test")


def seal():
    lock()
    check_seals("MIMOSA-TEACHING", "MIMOSA-READER-CORE", "MIMOSA-READER-CODE")


def commit(name, rows, act):
    if act == "export":
        write(name, rows)
    old = table(name)
    for r, s in zip(old, rows, strict=True):
        check(set(r) == set(s))
        for k, v in s.items():
            if k == "seconds":
                check(float(r[k]) > 0 and float(v) > 0)
            else:
                check(r[k] == str(v), f"Changed {name} {k} {r[k]} {v}")
    print(name, act, len(rows))


def frozen(r):
    f = stats_file(r["book"])
    check(f.stat().st_size == int(r["bytes"]) and digest(f) == r["sha"])
    with np.load(f) as z:
        a, b = z["moment"], z["cross"]
    check(
        a.shape == (len(DEPTHS), WIDTH + 1, WIDTH + 1)
        and b.shape == (len(DEPTHS), WIDTH + 1, 2 * P)
    )
    return a, b


def read_maps():
    r = table("mimosa_compress")
    f = beta_file()
    check({s["sha"] for s in r} == {digest(f)})
    with np.load(f) as z:
        maps, ids = z["beta"], z["omitted"]
    train = [int(t["book"]) for t in fitting()]
    check(ids.tolist() == [*train, -1] and maps.shape == (25, 3, WIDTH + 1, 2 * P))
    return {i: a for i, a in zip(ids, maps, strict=True)}


def fit_maps(act):
    held = [int(r["book"]) for r in fitting()]
    stats = table("mimosa_moments")
    check([int(r["book"]) for r in stats] == held and len(held) == 24)
    moments = list(map(frozen, stats))
    params = []
    records = []
    for j, key in enumerate([*held, -1]):
        beta, report = combine(moments, j if key >= 0 else None)
        params.append(beta)
        for k, (n, rho, err) in zip(DEPTHS, report, strict=True):
            records.append(dict(omitted=key, layer=k, words=int(n), ridge=rho, residual=err))
    f = beta_file()
    check(f.exists() == (act == "verify"))
    stamp = save(f, dict(beta=np.stack(params), omitted=np.array([*held, -1])))
    return [dict(**row, sha=stamp, bytes=f.stat().st_size) for row in records]


def fields(r):
    f = store_file(r["book"])
    check(f.stat().st_size == int(r["bytes"]) and digest(f) == r["sha"])
    values = np.load(f, mmap_mode="r")
    check(values.dtype == np.float16 and values.shape == (int(r["words"]), 2 * P * len(DEPTHS) + 2))
    check(np.isfinite(values).all())
    return values


def run(stage, act):
    seal()
    check(stage in STAGES and act in ("export", "verify"))
    if act == "verify":
        check_seals("MIMOSA-" + stage.upper() + "-READER")
    if stage != "probe":
        check_seals("MIMOSA-PROBE-READER")
    name = "mimosa_" + stage
    if stage == "probe":
        commit(name, probe(model(), model(True), reopen(fitting()[0])), act)
        return
    if stage == "compress":
        check_seals("MIMOSA-MOMENTS-READER")
        commit(name, fit_maps(act), act)
        read_maps()
        return
    train = stage == "moments"
    if train:
        rows = fitting()
    else:
        check_seals("MIMOSA-COMPRESS-READER")
        maps = read_maps()
        rows = [r for r in table("mimosa_inputs") if r["split"] == stage]
        check(len(rows) == dict(train=24, val=16, test=60)[stage])
    net = model()
    receipts = []
    for i, r in enumerate(rows):
        book = int(r["book"])
        data = reopen(r)
        if train:
            f = stats_file(book)
            signal, bill = accumulate(net, data, labels_for(r))
            check(f.exists() == (act == "verify"))
            sha = save(f, signal)
            omitted = "moments"
        else:
            f = store_file(book)
            check((book in maps) == (stage == "train"))
            omitted = book if stage == "train" else -1
            signal, bill = project(net, data, maps[omitted])
            if act == "export":
                with f.open("xb") as out:
                    np.save(out, signal)
            check(np.array_equal(signal, np.load(f, mmap_mode="r")))
            sha = digest(f)
        row = dict(book=book, part=r["split"], map=omitted, **bill, bytes=f.stat().st_size, sha=sha)
        if train:
            frozen(row)
        else:
            fields(row)
        receipts.append(row)
        print(stage, i + 1, book, bill["words"], round(bill["seconds"], 3), sha[:10], flush=True)
    commit(name, receipts, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
