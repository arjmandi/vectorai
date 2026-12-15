"""Verify every served passage and policy independently of timing."""

import csv
import sys
import time
from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.last import RULES
from src.last_report import aggregate, evaluate, intervals, prices, replay, verify_timers
from src.last_service import READERS, TARGETS, schedule, stages
from src.vertex_data import RESULTS, load, text, titles
from src.vertex_study import folder, read_csv, verify

from .common import write
from .hop_eval import Evidence
from .last_clock import DIMS, OUTPUT, check_contract, prepare, startup
from .last_kernel import read_record
from .last_read import CASES, PLACE
from .volume_data import full, gold


def csv_rows(name):
    with (RESULTS / ("last_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stored(b, split, indices):
    r = next(r for r in read_csv(split + "_ranks") if int(r["book"]) == b)
    path = folder(b) / "orders.npz"
    if digest(path) != r["orders"]:
        raise ValueError("Check archived reading")
    word = "word" if split == "test" else "word_gradient_1"
    offset = "offset" if split == "test" else "offset_gradient_1"
    with np.load(path, allow_pickle=False) as z:
        orders = {
            arm: z[key][indices, :8]
            for arm, key in (
                ("word", word),
                ("offset", offset),
                ("fine", "rate12"),
                ("original", "half"),
                ("bm", "bm"),
                ("reference", "reference"),
            )
        }
    depths = {}
    if split == "test":
        for tag in TARGETS:
            file = PLACE / f"{tag}-{b}.npz"
            row = next(r for r in csv_rows("ranks") if r["target"] == tag and int(r["book"]) == b)
            if digest(file) != row["sha256"]:
                raise ValueError("Calibration trace changed")
            with np.load(file, allow_pickle=False) as z:
                for rule in RULES:
                    j = CASES.index((0.05, rule))
                    arm = tag + "_" + rule
                    orders[arm] = z["support"][indices, j, 3:11]
                    depths[arm] = z["depth"][indices, j, 1]
    return orders, depths


def audit(b, split, app, shared, indexes, ids, clock):
    old, depths = stored(b, split, indexes)
    qs = load(b, "ask")[indexes]
    word = read_record(b, split, "word", shared)
    fine = read_record(b, split, "rate12", shared)
    base = word.evaluate(qs).value
    target = fine.evaluate(qs).value
    book = full(b)
    errors = np.zeros(4)
    for i, j in enumerate(indexes):
        s = book["questions"][j]
        q = app.encoder(s)
        val = {a: app.mem[a].full(q) for a in ("word", "offset", "fine")}
        val.update(bm=app.mem["bm"].single(s), original=app.mem["original"].full(q, app.step))
        delta = (
            np.abs(q - qs[i]).max(),
            np.abs(val["word"] - base[i]).max(),
            np.abs(val["fine"] - target[i]).max(),
            0.0,
        )
        errors = np.maximum(errors, delta)
        ref = replay(val, app.prices)
        for t, arm in enumerate(READERS):
            expected, m, calls = ref[arm]
            if (
                not np.array_equal(ids[i, t], expected)
                or m != clock[0, i, t, 5]
                or calls != clock[0, i, t, 6]
            ):
                raise ArithmeticError(
                    (
                        "Fresh call disagrees with serial audit",
                        b,
                        i,
                        arm,
                        m,
                        calls,
                        expected,
                        ids[i, t],
                        clock[0, i, t, 5:7],
                    )
                )
            u = sum(len(app.docs[k].encode("utf-8")) for k in expected)
            if u != clock[0, i, t, 7]:
                raise ArithmeticError("Wrong displayed paragraphs")
            if arm.startswith("reference_"):
                take = np.argsort(-val["word"], kind="stable")[:m].astype("i")
                g = app.mem["original"].prepare(q).read(take)
                errors[3] = max(errors[3], float(np.max(np.abs(g - val["original"][take]))))
    if errors.max() > 3e-6:
        raise ArithmeticError(("Excessive deviation", b, errors))
    checks = []
    for t, arm in enumerate(READERS):
        fixed = arm in old
        mismatch = (ids[:, t] != old[arm]).any(1) if fixed else None
        a = np.sort(ids[:, t], axis=1)
        lost = (a != np.sort(old[arm], axis=1)).any(1) if fixed else None
        checks.append(
            dict(
                book=b,
                method=arm,
                n=len(indexes),
                serial=len(indexes),
                differs=int(mismatch.sum()) if fixed else "",
                other_set=int(lost.sum()) if fixed else "",
                changed_depth=int(np.sum(clock[0, :, t, 5] != depths[arm]))
                if arm in depths
                else "",
                encoder=errors[0],
                cheap=errors[1],
                fine=errors[2],
                gather=errors[3],
            )
        )
    return old["reference"], checks


def load_block(b, split):
    file = OUTPUT / f"{b}.npz"
    item = next(r for r in csv_rows(split + "_calls") if int(r["book"]) == b)
    if digest(file) != item["sha256"] or digest(text(b)) != item["source"]:
        raise ValueError("Service trace changed")
    with np.load(file, allow_pickle=False) as t:
        ids = t["ids"]
        clock = t["times"]
        indexes = t["index"]
        if tuple(t["methods"]) != READERS or tuple(t["headers"]) != DIMS:
            raise ValueError("Check service format")
    n = int(item["requests"])
    if (
        len(indexes) != n
        or ids.shape != (n, len(READERS), 8)
        or int(item["calls"]) != n * len(READERS) * 2
        or abs(clock[..., 0].sum() - float(item["seconds"])) > 1e-10
        or not np.array_equal(indexes, np.arange(n))
    ):
        raise ValueError("Incomplete panel")
    verify_timers(clock, schedule(n, b))
    return ids, clock, indexes


def main(split):
    check_contract(split)
    verify("LAST-VERIFY.sha256")
    verify("LAST-PRACTICE.sha256" if split == "val" else "LAST-HELD.sha256")
    model, shared, _ = startup()
    by_arm = {key: defaultdict(list) for key in READERS}
    per_arm = {key: [] for key in READERS}
    books = []
    hops = []
    checks = []
    charges = []
    (hardware,) = csv_rows(split + "_hardware")
    now = time.perf_counter()
    for b in titles(split):
        ids, clock, index = load_block(b, split)
        book = full(b)
        if split == "test" and len(index) != len(book["questions"]):
            raise ValueError("Some questions omitted")
        app, _ = prepare(b, split, model, shared, book["docs"])
        truth, rows = audit(b, split, app, shared, index, ids, clock)
        del app
        checks.extend(rows)
        meta = Evidence(book, gold(b))
        setup = {r["label"]: r for r in csv_rows(split + "_setup") if int(r["book"]) == b}
        if split == "test":
            inputs = {
                k: float(
                    next(r["seconds"] for r in read_csv("test_" + file) if int(r["book"]) == b)
                )
                for k, file in (("codes", "codes"), ("original", "docs"))
            }
            charges.extend(prices(b, stages(b, inputs, read_csv("test_costs")), setup, hardware))
        else:
            charges.extend(prices(b, {a: 0.0 for a in READERS}, setup, hardware))
        hops.append(meta.hops[index])
        books.append(np.full(len(index), b))
        for t, arm in enumerate(READERS):
            detail = evaluate(ids[:, t], meta, index, truth)
            first = clock[:, :, t, :].mean(0)
            for k, v in enumerate(DIMS[:-1]):
                detail[v] = first[:, k]
            for k, v in detail.items():
                by_arm[arm][k].append(v)
            per_arm[arm].append(clock[:, :, t, 0])
        print(split, b, len(index), round(time.perf_counter() - now, 3), flush=True)
    save = {a: {k: np.concatenate(f) for k, f in v.items()} for a, v in by_arm.items()}
    y = {a: np.concatenate(blocks, axis=1) for a, blocks in per_arm.items()}
    b = np.concatenate(books)
    x, unit, cost = aggregate(b, np.concatenate(hops), save, y, charges)
    write(f"last_{split}_verification", checks)
    write(f"last_{split}_service", x)
    if split == "test":
        write("last_test_costs", cost)
        write("last_test_volumes", unit)
        write("last_test_intervals", intervals(b, save))
    for row in cost:
        print(row["method"], round(row["mean"] * 1000, 3), round(row["p95"] * 1000, 3), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
