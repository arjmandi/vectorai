"""Independent check of every committed delivery's text and grade."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check, nested
from src.guten_delivery import deliver, verify
from src.guten_service import signature
from src.guten_session import ALL, DYNAMIC, PRIMARY, READERS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import path, review
from .guten_live import FINAL, TABLE, orders
from .guten_marks import labels
from .reader_replay import records

HITS = OUT / "guten-live-hits.npz"


def inspect_one(a, r, k):
    n = len(a["starts"])
    x = a["history"]
    w = a["work"]
    check(a["gain"].shape == a["starts"].shape == (30, 3) and np.all(a["gain"] >= 0))
    check(x.shape == (n, 32) and w.shape == (n, 32, 2) and (x >= 0).all() and (w >= 0).all())
    check((x <= 32).all() and r["method"] == k and int(r["questions"]) == n)
    check(int(r["pairs"]) == (x > 0).sum() and int(r["rounds"]) == x.max())
    check(((w > 0) == (x[..., None] > 0)).all() and (w[:, :, 0] >= w[:, :, 1]).all())
    check([int(r["tokens"]), int(r["calls"])] == w.sum((0, 1)).tolist())
    check(int(r["padded"]) >= int(r["tokens"]) and int(r["batches"]) >= int(r["rounds"]))
    for s in x:
        paid = s[s > 0]
        if len(paid):
            check(np.array_equal(np.unique(paid), np.arange(1, paid.max() + 1)))
            if k == PRIMARY:
                check(len(set(paid)) == len(paid))
        if k not in DYNAMIC:
            count = (
                32
                if k == ALL
                else 0
                if k == "initial"
                else int(k.removeprefix("read").removeprefix("prior"))
            )
            check(len(paid) == count and (paid == 1).all())
            if k.startswith("read"):
                check((s[:count] == 1).all())
    iterations = int(x.max(1).sum() + n) if k in DYNAMIC else n
    check(int(r["solves"]) == iterations)


def ledger():
    check_seals(
        "GUTEN-LIVE-CODE",
        "GUTEN-LIVE-DELIVERIES",
        "GUTEN-LIVE-GRADE-CODE",
        "GUTEN-TIMING-PLAN",
        "GUTEN-SERVICE",
        "GUTEN-SESSION",
    )
    receipt = records(TABLE + "device")[0]
    check(receipt["sha"] == digest(FINAL) and int(receipt["archive"]) == FINAL.stat().st_size)
    with np.load(FINAL) as h:
        z = dict(h)
    check(tuple(z.pop("methods")) == READERS)
    ids = z.pop("book")
    spine = catalog("test")
    check(ids.tolist() == [int(m["book"]) for m in spine])
    check(set(z) == {"ids", "history", "work", "starts", "gain"})
    times = records(TABLE + "times")
    proofs = records(TABLE + "checks")
    logs = records(TABLE + "books")
    by_key = {(r["book"], r["method"]): r for r in times}
    cert = {(r["book"], r["method"]): r for r in proofs}
    check(len(by_key) == len(times) == len(spine) * len(READERS))
    check(len(cert) == len(proofs) == len(spine) * len(DYNAMIC))
    check(len(logs) == len(spine))
    for (m, sequence), r in zip(orders(spine), logs, strict=True):
        check(m["book"] == r["book"] and m["input"] == r["input"])
        for j, k in enumerate(sequence):
            check(int(by_key[m["book"], k]["order"]) == j)
    for i, m in enumerate(spine):
        f = READERS.index(ALL)
        n = int(m["words"])
        check(nested(z["starts"][i], n).all() and (z["ids"][i] == z["ids"][i, f]).all())
        check(
            (z["ids"][i] >= 0).all() and np.all(np.diff(np.sort(z["ids"][i], axis=2), axis=2) > 0)
        )
        for j, k in enumerate(READERS):
            item = {name: data[i, j] for name, data in z.items()}
            row = by_key[m["book"], k]
            inspect_one(item, row, k)
            paid = item["history"] > 0
            check(np.array_equal(item["work"][paid], z["work"][i, f][paid]))
            if k in DYNAMIC:
                c = cert[m["book"], k]
                check(c["acquired"] == row["pairs"] and c["certificates"] == row["questions"])
                check(0 <= int(c["different"]) <= int(c["acquired"]))
                for t, key in (("displays", "starts"), ("scores", "gain")):
                    diff = (item[key] != z[key][i, f]).any(-1).sum()
                    check(int(c[t]) == diff)
    return z, by_key


def grade():
    check_seals("GUTEN-TEST-REPORT", "GUTEN-GRADE-CODE", "GUTEN-TEST-GRADES")
    check(not HITS.exists() and not (RESULTS / (TABLE + "screens.csv")).exists())
    z, by_key = ledger()
    groups = labels("test")
    with np.load(path("test")) as h:
        expected = h["length"]
        found = h["found"]
    result = []
    rows = []
    for i, m in enumerate(catalog("test")):
        shelf, marks, task = targets(m, groups)
        for j, k in enumerate(READERS):
            r = by_key[m["book"], k]
            x = z["starts"][i, j]
            payload = deliver(shelf, x)
            check(r["output"] == signature(payload))
            check(all(int(r[key]) == val for key, val in verify(shelf, x, payload).items()))
        hits, info = review(shelf, marks, task, z["starts"][i].transpose(1, 0, 2))
        check(
            np.array_equal(hits["length"], expected[i]) and np.array_equal(hits["found"], found[i])
        )
        result.append(hits["hits"].transpose(1, 0, 2))
        rows.append(dict(book=m["book"], **info))
        print(i + 1, m["book"], info["unique"], flush=True)
    truth = np.stack(result)
    with HITS.open("xb") as h:
        np.savez_compressed(h, hits=truth)
    with np.load(HITS) as h:
        check(np.array_equal(h["hits"], truth))
    write(TABLE + "screens", rows)
    print("verified", truth.shape, HITS.stat().st_size, digest(HITS))


if __name__ == "__main__":
    check(len(sys.argv) == 1)
    grade()
