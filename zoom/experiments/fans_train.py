"""Calibrate inverse shortlist requirements with the earlier numerical targets."""

import csv
import sys
import time

import numpy as np

from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.fans import CALIBRATION, RULES, Book, tree
from src.fans_menu import CONTROLS, requirements, select_rates
from src.gauge import KEYS, K, unit
from src.vertex_atlas import BANK, DIRECTIONS, Atlas
from src.vertex_data import TOTAL, load, titles
from src.vertex_packet import restore
from src.vertex_study import folder, pack, read_csv, verify

from . import gauge_read as previous

HOME = CACHE / "fans"


def save(name, table):
    dest = RESULTS / f"fans_{name}.csv"
    temp = dest.with_suffix(".stage")
    if not table or not table[0]:
        raise ValueError("Empty result")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    temp.replace(dest)


def read(name):
    with (RESULTS / f"fans_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def ready(split):
    previous.verify_stage(split)
    verify("GAUGE-" + split.upper() + ".sha256", (f"results/gauge_{split}_ranks.csv",))
    verify("FANS.sha256")
    if split == "test":
        verify("FANS-CHOICES.sha256", ("results/fans_val_choices.csv",))
    stats = read_csv("atlas")[0]
    if digest(BANK) != stats["sha256"] or digest(DIRECTIONS) != stats["directions"]:
        raise ValueError("Wrong bank")
    return Atlas.read(BANK.read_bytes()), unit(
        np.load(DIRECTIONS, allow_pickle=False)[:CALIBRATION]
    )


def previous_ranks(split, b):
    if b not in titles(split):
        raise ValueError("Check book assignment")
    r = next(k for k in previous.read(f"{split}_ranks") if int(k["book"]) == b)
    f = previous.file(b)
    if digest(f) != r["sha256"]:
        raise ValueError("Expected the sealed reference")
    with np.load(f, allow_pickle=False) as t:
        ids = t["ids"]
        if ids.shape != (int(r["n"]), len(KEYS), K) or tuple(t["keys"]) != KEYS:
            raise ValueError("Wrong reference shape")
        return dict(zip(KEYS, np.moveaxis(ids, 1, 0), strict=True)), t["reference"]


def packet(split, b):
    meta = next(r for r in read_csv(split + "_seals") if int(r["book"]) == b)
    if digest(folder(b) / "sealed.json") != meta["seal"]:
        raise ValueError("Changed book identity")
    key = "word_gradient_1" if split == "val" else "word"
    row = next(r for r in read_csv(split + "_records") if int(r["book"]) == b and r["key"] == key)
    file = pack(b, row["sha256"])
    if (
        digest(file) != row["sha256"]
        or row["fit"] != "gradient"
        or int(row["probes"]) != 256
        or row["group"] != "word"
        or float(row["ridge"]) != 1.5
    ):
        raise ValueError("Changed writer")
    return file, bytes.fromhex(meta["source"])


def prepare(split, b, shared, calibration):
    path, signature = packet(split, b)
    t0 = time.perf_counter()
    record = restore(path.read_bytes(), shared, signature)
    book = Book(record)
    t1 = time.perf_counter()
    book.fit(calibration)
    t2 = time.perf_counter()
    return (
        book,
        record,
        dict(
            load_packet=t1 - t0,
            calibrate=t2 - t1,
            stored=path.stat().st_size,
            live=book.size,
            extra=book.radius.nbytes,
            types=book.types,
            edges=book.entries,
            bank=BANK.stat().st_size,
        ),
    )


def main():
    shared, calibration = ready("val")
    counts = []
    receipt = []
    start = time.perf_counter()
    for b in titles("val"):
        book, _, info = prepare("val", b, shared, calibration)
        raw = load(b, "ask")
        targets = previous_ranks("val", b)[0]["direct"]
        h = []
        for x, r in zip(unit(raw), targets, strict=True):
            t = tree(x)
            fixed = book.affine(x)
            data = []
            for plan in RULES:
                v, delta = plan.reduce(x, t)
                y = book.support(v) + fixed
                if plan.kind == "radius":
                    y += delta * book.radius
                data.append(requirements(y, r))
            h.append(np.stack(data))
        counts.extend(h)
        receipt.append(dict(book=b, n=len(raw), **info))
        print(
            "inverse", b, len(raw), len(counts), round(time.perf_counter() - start, 3), flush=True
        )
    data = np.stack(counts)
    if data.shape != (TOTAL["val"][0], len(RULES), 2, K):
        raise ArithmeticError("Wrong cohort")
    output = []
    names = set()
    for i, plan in enumerate(RULES):
        for chosen, meta in select_rates(plan, data[:, i]):
            if chosen.name in names:
                raise ArithmeticError("Duplicated plan")
            names.add(chosen.name)
            output.append(dict(method=chosen.name, **meta))
    for control in CONTROLS:
        if control.name in names:
            continue
        c = data[:, 0, 0]
        keep = c <= control.gate.count
        output.append(
            dict(
                method=control.name,
                admissible=1,
                ordered=int(keep.all(axis=1).sum()),
                retained=int(keep.sum()),
                omitted=int((~keep).sum()),
            )
        )
    save("val_training", receipt)
    save("val_menu", output)
    print("calibrated", len(output), "policies", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["val"]:
        raise ValueError("This phase is restricted to development")
    main()
