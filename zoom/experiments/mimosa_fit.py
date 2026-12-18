"""Train the models from unmarked inputs and fitting-only interval labels, then refit."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT
from src.guten import check
from src.mimosa import KEEP
from src.mimosa_features import Source, count_intervals, labels, statistics
from src.mimosa_fit import EPOCHS, FEATURES, HEADS, coordinate_file, file, fit, initialize
from src.mimosa_teach import PARTS, label_file
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .guten_data import catalog, inputs
from .mimosa_inputs import reopen
from .mimosa_reader import commit, fields, seal


def lock(part):
    seal()
    check(part in ("train", "val", "test"))
    check_seals(
        "MIMOSA-MOMENTS-READER",
        "MIMOSA-COMPRESS-READER",
        "MIMOSA-" + part.upper() + "-READER",
        "MIMOSA-SPANS-PLAN",
        "MIMOSA-SPANS-CORE",
        "MIMOSA-FIT-PLAN",
        "MIMOSA-FIT-CORE",
        "MIMOSA-FIT-CODE",
    )


def records(part):
    rows = {r["book"]: r for r in table("mimosa_inputs") if r["split"] == part}
    with np.load(OUT / "guten_ranks.npz") as f:
        names = f["methods"]
        all_ranks = dict(zip(f["order"], f["ranks"], strict=True))
    for meta, receipt in zip(catalog(part), table("mimosa_" + part), strict=True):
        idx = meta["book"]
        r = rows[idx]
        check(
            receipt["book"] == idx
            and receipt["part"] == part
            and receipt["map"] == (idx if part == "train" else "-1")
            and r["identity"] == meta["input"]
        )
        book = inputs(meta)
        p = Source.from_book(int(idx), book, reopen(r), all_ranks[int(idx)], names)
        values = fields(receipt)
        check(len(values) == p.ptr[-1])
        yield p, values


def training(kind):
    h = PARTS.index(kind)
    records0, truths, audit = [], [], []
    labels_sha = {int(r["book"]): r["sha"] for r in table("mimosa_teaching") if r["kind"] == kind}
    for p, values in records("train"):
        y = p.inputs(values, h)
        check((y.x.shape[1], y.z.shape[1]) == FEATURES)
        f = label_file(p.id)
        check(digest(f) == labels_sha[p.id])
        with np.load(f) as z:
            gold, skipped = labels(p.ptr, z["choices"], h)
        words = len(y.x)
        cand = count_intervals(p.ptr).reshape(-1, KEEP).sum(1)
        n = len(cand)
        check(n == 30)
        records0.append(y)
        truths.append(gold)
        audit.append(
            dict(
                kind=kind,
                book=p.id,
                questions=n,
                words=words,
                intervals=int(cand.sum()),
                largest=int(cand.max()),
                targets=len(gold),
                empty=n - len(np.unique(gold[:, 0] // KEEP)),
                too_long=skipped,
                mark_hash=fingerprint(gold),
                feature_hash=fingerprint(y.ptr, y.anchor, y.x, y.z),
            )
        )
    check(len(records0) == 24)
    stats = statistics(records0)
    for r in records0:
        r.normalize(stats)
    return records0, truths, audit, stats


def persist(act, path, kind, mode, epoch, data):
    check(path.exists() == (act == "verify"))
    stamp = save(path, data)
    return dict(
        kind=kind,
        mode=mode,
        epoch=epoch,
        values=sum(v.size for v in data.values()),
        fingerprint=fingerprint(*[data[k] for k in sorted(data)]),
        bytes=path.stat().st_size,
        sha=stamp,
    )


def stored(kind, mode, epoch):
    check(kind in PARTS and (mode in HEADS or mode == "scales"))
    key = (kind, mode, epoch)
    rows = [
        r for r in table("mimosa_models_" + kind) if (r["kind"], r["mode"], int(r["epoch"])) == key
    ]
    (receipt,) = rows
    f = coordinate_file(kind) if mode == "scales" else file(*key)
    check(f.stat().st_size == int(receipt["bytes"]) and digest(f) == receipt["sha"])
    with np.load(f) as z:
        a = dict(z)
    check(fingerprint(*[a[k] for k in sorted(a)]) == receipt["fingerprint"])
    if mode != "scales":
        e = initialize()
        check(
            a.keys() == e.keys()
            and all(v.shape == e[k].shape and v.dtype == np.float32 for k, v in a.items())
        )
    return a


def run(kind, act):
    check(kind in PARTS and act in ("export", "verify"))
    lock("train")
    if act == "verify":
        check_seals("MIMOSA-FIT-" + kind.upper())
    start = clock()
    data, truths, audit, stats = training(kind)
    models = [persist(act, coordinate_file(kind), kind, "scales", 0, stats)]
    losses = []
    print(
        act,
        kind,
        len(data),
        sum(r["intervals"] for r in audit),
        round(clock() - start, 2),
        flush=True,
    )
    for mode in HEADS:
        for report, weights in fit(data, truths, mode):
            epoch = report["epoch"]
            losses.append(dict(kind=kind, mode=mode, **report))
            if epoch in EPOCHS:
                models.append(persist(act, file(kind, mode, epoch), kind, mode, epoch, weights))
                print(
                    act,
                    kind,
                    mode,
                    epoch,
                    round(report["loss"], 6),
                    report["clipped"],
                    round(clock() - start, 2),
                    flush=True,
                )
    commit("mimosa_training_" + kind, audit, act)
    commit("mimosa_models_" + kind, models, act)
    commit("mimosa_losses_" + kind, losses, act)
    for row in models:
        stored(kind, row["mode"], row["epoch"])


if __name__ == "__main__":
    run(*sys.argv[1:])
