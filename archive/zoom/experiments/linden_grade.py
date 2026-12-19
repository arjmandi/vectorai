"""Re-score complete pair ledgers, costs and the strongest reselected controls."""

import sys

import numpy as np

from src.guten import check
from src.linden import HOME
from src.linden_bill import PLANS, READERS, charges, match_offsets, paired
from src.linden_cost import debit, transfers
from src.pine_data import Book, chunks
from src.poplar import layout
from src.rowan_data import DATA, digest
from src.sumac_data import table
from src.velocity_store import check_seals

from .linden_read import earlier
from .poplar_grade import METRICS, publish, summarize


def historical(stage, counts):
    pool = {}
    for name in ("aspen", "poplar", "laurel", "pine"):
        for r in table(name + "_articles"):
            if r.get("stage", "check") != stage:
                continue
            key = (
                name,
                r["reader"],
                r.get("selector", r.get("method")),
                float(r["rate"]),
                r.get("mode", "omit"),
            )
            h = int(r["article"])
            check(0 <= h < len(counts) and int(r["n"]) == counts[h])
            if key not in pool:
                pool[key] = np.full((len(counts), len(METRICS)), np.nan)
            check(np.isnan(pool[key][h]).all())
            pool[key][h] = [float(r[k]) for k in METRICS]
    check(len(pool) == (288 if stage == "check" else 238))
    check(all(np.isfinite(v).all() for v in pool.values()))
    for model in ("original", "adapted"):
        ref = pool["poplar", model, "full", 1.0, "omit"]
        for k, r in pool.items():
            if k[1:4] == (model, "full", 1.0):
                check(np.allclose(r[:, :5], ref[:, :5], atol=1e-10, rtol=0))
    return pool


def reconstruct(book, z):
    check(np.array_equal(z["ask"], book.data.ask) and np.array_equal(z["addr"], book.data.addr))
    check(z["answer"].shape == (len(PLANS), len(READERS), 2048, 6))
    flow = np.zeros((len(PLANS), 5), np.int64)
    for ix in chunks(book.data.lengths):
        p = book.data.batch(ix)
        forecast = book.inputs(ix, p)
        for j, (method, rate, _) in enumerate(PLANS):
            path = layout(p, forecast, method, rate)
            for k, row in charges(p, path).items():
                check(np.array_equal(z[k][j, ix], row))
            flow[j] += transfers(p, path)
    return flow


def address_marks(book, z):
    with np.load(DATA / (book.data.name + "_labels.npz")) as labels:
        check(np.array_equal(labels["labels"][book.data.ask[::2]], book.data.addr[::2]))
        bounds = labels["bounds"]
    cluster = np.unique(book.data.title[::2], return_inverse=True)[1]
    result = {}
    for i, reader in enumerate(READERS):
        for j, plan in enumerate(PLANS):
            hit, pred = match_offsets(book.data, z["answer"][j, i], bounds)
            check((pred[:, 1] > pred[:, 0]).all() and (pred[:, 0] >= 0).all())
            result[reader, *plan] = np.bincount(cluster, weights=hit).astype(int)
    return result


def grade(stage):
    book = Book.load(stage)
    (rec,) = table("linden_" + stage + "_read")
    path = HOME / (stage + "-reads.npz")
    check(digest(path) == rec["sha"])
    with np.load(path) as a:
        z = dict(a)
    flow = reconstruct(book, z)
    reference = earlier(stage, book)["answer"][0, 0]
    baseline = [reference] * len(READERS)
    logs, details, groups, counts = summarize(stage, book, z, READERS, PLANS, baseline)
    profiles = historical(stage, counts)
    offsets = address_marks(book, z)
    for r in groups:
        key = r["reader"], r["selector"], r["rate"], r["mode"]
        r["offset"] = int(offsets[key][r["article"]])
        check(0 <= r["offset"] <= r["source"] <= r["n"])
    for key, v in logs.items():
        profiles["linden", *key] = details[key]
        j = PLANS.index(key[1:])
        if key[0] == "previous" and ("poplar", "adapted", *key[1:]) in profiles:
            check(
                np.allclose(
                    profiles["poplar", "adapted", *key[1:]][:, :5],
                    details[key][:, :5],
                    rtol=0,
                    atol=1e-10,
                )
            )
        sums = {
            k: z[k][j].sum() for k in ("stored", "msg", "padded_msg", "inactive", "source_visits")
        }
        v.update(debit(key[0], v, sums, flow[j]))
        v.update(offset=offsets[key].sum() / counts.sum())
    pairs = paired(stage, counts, profiles)
    for r in pairs:
        if (
            r["primary"]
            and r["metric"] == "f1"
            and r["against"] in ("equal", "no_message", "adapted")
        ):
            print(
                stage,
                r["against"],
                r["controls"],
                r["mine"],
                r["rival"],
                r["low"],
                r["high"],
                flush=True,
            )
    return list(logs.values()), groups, pairs


def main(action):
    check_seals(
        "LINDEN-PLAN",
        "LINDEN-CHECK-PLAN",
        "LINDEN-BILL",
        "LINDEN-COST",
        "LINDEN-READ-CODE",
        "LINDEN-GRADE-CODE",
        "LINDEN-TUNE-READ",
        "LINDEN-CHECK-READ",
        "POPLAR-SCORES",
        "ASPEN-SCORES",
        "LAUREL-SCORES",
        "PINE-REPORT",
    )
    publish("linden", ("tune", "check"), grade, {"export": False, "verify": True}[action])


if __name__ == "__main__":
    main(*sys.argv[1:])
