"""Audit purchase counts and replay the actual text of the new service calls."""

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check, nested
from src.guten_delivery import deliver, verify
from src.guten_service import signature
from src.pool import memory
from src.pool_service import MODES, fingerprint
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_live import orders
from .defer_live_grade import inspect_current
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import path, review
from .guten_marks import labels
from .pool_lists import OUTFILE
from .pool_live import FINAL, TABLE, rotation, schedule
from .reader_replay import records
from .veto_views import arrays, save

HITS = OUT / "pool-live-hits.npz"


def ledger():
    check_seals(
        "POOL-LIVE-DELIVERIES",
        "POOL-LIVE-CODE",
        "POOL-LIVE-PLAN",
        "POOL-LIVE-PILOT",
        "POOL-LIVE-GRADE-CODE",
        "POOL-LISTS",
        "POOL-WRITE",
        "POOL-CORE",
        "POOL-CHOICE",
        "SPARSE-WRITE",
        "SPARSE-LIVE-DELIVERIES",
        "DEFER-LIVE-GRADE-CODE",
        "DEFER-LIVE-CODE",
    )
    system, primary = schedule()
    names = list(system)
    spine = catalog("test")
    receipt = records(TABLE + "device")[0]
    check(receipt["sha"] == digest(FINAL) and int(receipt["archive"]) == FINAL.stat().st_size)
    check(receipt["primary"] == primary and int(receipt["books"]) == len(spine) == 60)
    data = arrays(FINAL)
    check(
        data.pop("methods").tolist() == names
        and data.pop("book").tolist() == [int(m["book"]) for m in spine]
    )
    check(set(data) == {"starts", "gain", "history", "work", "ids", "expanded"})
    check(
        data["starts"].shape == data["gain"].shape == (60, len(names), 30, 3)
        and np.all(data["gain"] >= 0)
    )
    times = records(TABLE + "times")
    proofs = records(TABLE + "checks")
    logs = records(TABLE + "books")
    lookup = {(r["book"], r["method"]): r for r in times}
    cert = {(r["book"], r["method"]): int(r["verified"]) for r in proofs}
    check(
        len(lookup) == len(times) == 60 * len(names)
        and len(proofs) == len(cert) == 540
        and len(logs) == 60
    )
    written = records(TABLE + "writing")
    check(len(written) == 300)
    for position, ((m, sequence), log) in enumerate(zip(orders(spine, system), logs, strict=True)):
        check(m["book"] == log["book"] and m["input"] == log["input"])
        for j, k in enumerate(sequence):
            check(int(lookup[m["book"], k]["order"]) == j)
        for j, mode in enumerate(rotation(position)):
            z = written[5 * position + j]
            check(z["book"] == m["book"] and z["mode"] == mode and int(z["slot"]) == j)
            check(float(z["encoding"]) > 0 and int(z["padded"]) >= int(z["pieces"]) > 0)
    ranks = arrays(OUTFILE)
    prior = arrays(OUT / "sparse-live.npz")
    check(prior["book"].tolist() == [int(m["book"]) for m in spine])
    for b, m in enumerate(spine):
        k = m["book"]
        h = ranks["book"].tolist().index(int(k))
        x = data["ids"][b]
        check(
            (x >= 0).all()
            and (x < ranks["offset"][h + 1] - ranks["offset"][h]).all()
            and (np.diff(np.sort(x, axis=2), axis=2) > 0).all()
        )
        check(nested(data["starts"][b], int(m["words"])).all())
        # The same question and site must always incur the same unpadded bill.
        seen = {}
        for j, key in enumerate(names):
            mode, rule = system[key]
            stats = lookup[k, key]
            item = {t: a[b, j] for t, a in data.items()}
            inspect_current(item, dict(stats, method=rule.name), rule)
            check(
                int(stats["question_padded"]) >= int(stats["question_tokens"]) > 0
                and float(stats["encode"]) > 0
            )
            if mode == "dense":
                index = prior["methods"].tolist().index(key)
                check(np.array_equal(x[j], prior["ids"][b, index]))
            else:
                index = ranks["names"].tolist().index(mode)
                check(np.array_equal(x[j], ranks["ids"][h, :, index]))
            if rule.family != "fixed":
                check(cert[k, key] == 30)
            for i, c in zip(*np.nonzero(item["history"]), strict=True):
                address = (i, x[j, i, c])
                price = tuple(item["work"][i, c])
                check(seen.setdefault(address, price) == price)
    return data, names, lookup


def verify_memories():
    from .pool_write import restore
    from .sparse_write import restore as dense

    previous = {r["book"]: r for r in records("sparse_write")}
    small = {(r["book"], r["model"]): r for r in records("pool_write")}
    receipts = {(r["book"], r["mode"]): r for r in records(TABLE + "writing")}
    logged = []
    for m in catalog("test"):
        book = m["book"]
        earlier = {}
        for mode in MODES:
            r = receipts[book, mode]
            if mode == "dense":
                src = previous[book]
                x = dense(m, src)
                expected = {
                    k: int(src["child_" + k]) + int(src["passage_" + k])
                    for k in ("chunks", "pieces", "padded")
                }
            else:
                key, rule = mode.split("_")
                src = small[book, key]
                if key not in earlier:
                    earlier[key] = restore(m, src)
                x = memory(earlier[key], rule)
                base = "child" if rule == "local" else "passage"
                expected = {k: int(src[base + "_" + k]) for k in ("chunks", "pieces", "padded")}
            check(all(int(r[k]) == v for k, v in expected.items()))
            check(r["sha"] == fingerprint(x))
            logged.append(
                dict(
                    book=book,
                    mode=mode,
                    sha=r["sha"],
                    archive=src["sha"],
                    rows=sum(len(v) for v in x.values()),
                    vectors=sum(v.nbytes for v in x.values()),
                )
            )
    check(len(logged) == len(receipts) == 300)
    return logged


def grade():
    check_seals("GUTEN-TEST-REPORT", "GUTEN-GRADE-CODE", "GUTEN-TEST-GRADES")
    check(not HITS.exists() and not (RESULTS / (TABLE + "screens.csv")).exists())
    z, names, lookup = ledger()
    memory_log = verify_memories()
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
    write(TABLE + "memories", memory_log)
    print("verified", len(rows), HITS.stat().st_size, digest(HITS))


if __name__ == "__main__":
    grade()
