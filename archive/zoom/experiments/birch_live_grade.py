"""Verify paid work with a clean ledger, then grade delivered text in a separate step."""

import numpy as np

from src.birch import BASE, SHAPES
from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import check, nested
from src.guten_delivery import deliver, verify
from src.guten_service import signature
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .birch_board import OLD, board
from .birch_live import FINAL, TABLE
from .common import write
from .defer_live import orders
from .defer_live_grade import inspect_current
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import path, review
from .guten_marks import labels
from .pool_lists import OUTFILE
from .reader_replay import records
from .veto_views import arrays, save

HITS = OUT / "birch-live-hits.npz"


def check_ranks(ids, ranks, h, mode):
    check(ids.shape == (60, 30, 32) and ranks.ndim == 4 and ranks.shape[1:] == (30, 6, 32))
    check((ids == ranks[h, :, mode]).all())


def ledger():
    check_seals(
        "BIRCH-LIVE-DELIVERIES",
        "BIRCH-LIVE-CODE",
        "BIRCH-LIVE-PLAN",
        "BIRCH-LIVE-PILOT",
        "BIRCH-LIVE-GRADE-CODE",
        "SPRUCE-HOST-CODE",
        "POOL-LIVE-GRADES",
        "POOL-CHOICE",
        "POOL-LISTS",
        "DEFER-LIVE-GRADE-CODE",
        "DEFER-LIVE-CODE",
    )
    system = board()
    names = list(system)
    spine = catalog("test")
    receipt = records(TABLE + "device")[0]
    check(receipt["sha"] == digest(FINAL) and int(receipt["archive"]) == FINAL.stat().st_size)
    check(int(receipt["books"]) == len(spine) == 60 and len(names) == 60)
    z = arrays(FINAL)
    check(
        z.pop("methods").tolist() == names
        and z.pop("book").tolist() == [int(m["book"]) for m in spine]
    )
    check(set(z) == {"starts", "gain", "history", "work", "ids", "expanded"})
    check(
        z["starts"].shape == z["gain"].shape == (60, len(names), 30, 3) and np.all(z["gain"] >= 0)
    )
    times = records(TABLE + "times")
    proofs = records(TABLE + "checks")
    logs = records(TABLE + "books")
    lookup = {(r["book"], r["method"]): r for r in times}
    cert = {(r["book"], r["method"]): (int(r["verified"]), int(r["matched"])) for r in proofs}
    check(
        len(lookup) == len(times) == 60 * len(names)
        and len(proofs) == len(cert) == 60 * sum(p.family != "fixed" for _, p in system.values())
        and len(logs) == 60
    )
    mem = {r["book"]: r for r in records("pool_live_memories") if r["mode"] == SOURCE}
    check(len(mem) == 60)
    for (m, sequence), log in zip(orders(spine, system), logs, strict=True):
        check(m["book"] == log["book"] and m["input"] == log["input"])
        r = mem[m["book"]]
        check(
            r["sha"] == log["memory"]
            and r["vectors"] == log["vectors"]
            and r["archive"] == log["source"]
        )
        for j, k in enumerate(sequence):
            check(int(lookup[m["book"], k]["order"]) == j)
    ranks = arrays(OUTFILE)
    source_index = ranks["names"].tolist().index(SOURCE)
    for b, m in enumerate(spine):
        key = m["book"]
        h = ranks["book"].tolist().index(int(key))
        check_ranks(z["ids"][b], ranks["ids"], h, source_index)
        check(nested(z["starts"][b], int(m["words"])).all())
        seen = {}
        for j, k in enumerate(names):
            mode, rule = system[k]
            if rule.family != "fixed":
                check(cert[key, k] == (30, 960))
            stats = lookup[key, k]
            item = {t: a[b, j] for t, a in z.items()}
            inspect_current(item, dict(stats, method=rule.name), rule)
            network = SHAPES[BASE if mode == OLD else mode]
            check(int(stats["macs"]) == network.work(item["work"][:, :, 0]).sum())
            check(int(stats["split"]) == 0 and int(stats["pairs"]) == int(stats["calls"]))
            padded = int(stats["padded"])
            square = int(stats["squares"])
            check(
                0 <= int(stats["longest"]) <= 512
                and (item["work"][:, :, 0] ** 2).sum() <= square <= int(stats["longest"]) * padded
            )
            check(
                int(stats["issued"]) == padded * network.linear + square * network.attention
                and int(stats["issued"]) >= int(stats["macs"])
            )
            check(
                int(stats["question_padded"]) >= int(stats["question_tokens"]) > 0
                and float(stats["encode"]) > 0
            )
            for i, c in zip(*np.nonzero(item["history"]), strict=True):
                address = (i, c)
                price = tuple(item["work"][i, c])
                check(seen.setdefault(address, price) == price)
    return z, names, lookup


def grade():
    check_seals("GUTEN-TEST-REPORT", "GUTEN-GRADE-CODE", "GUTEN-TEST-GRADES")
    check(not HITS.exists() and not (RESULTS / (TABLE + "screens.csv")).exists())
    z, names, lookup = ledger()
    groups = labels("test")
    expected = arrays(path("test"))
    result = []
    rows = []
    for b, m in enumerate(catalog("test")):
        shelf, marks, task = targets(m, groups)
        for j, key in enumerate(names):
            r = lookup[m["book"], key]
            x = z["starts"][b, j]
            output = deliver(shelf, x)
            check(r["output"] == signature(output))
            check(all(int(r[t]) == v for t, v in verify(shelf, x, output).items()))
        hits, info = review(shelf, marks, task, z["starts"][b].transpose(1, 0, 2))
        check(all(np.array_equal(hits[k], expected[k][b]) for k in ("length", "found")))
        result.append(hits["hits"].transpose(1, 0, 2))
        rows.append(dict(book=m["book"], **info))
        print("checked", b + 1, m["book"], info["unique"])
    save(False, HITS, dict(hits=np.stack(result)))
    write(TABLE + "screens", rows)
    print("verified", len(rows), HITS.stat().st_size, digest(HITS))


if __name__ == "__main__":
    grade()
