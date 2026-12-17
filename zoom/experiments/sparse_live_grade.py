"""Audit purchase counts and replay the actual text of the new service calls."""

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check, nested
from src.guten_delivery import deliver, verify
from src.guten_service import signature
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_live import orders
from .defer_live_grade import inspect_current
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import path, review
from .guten_marks import labels
from .reader_replay import records
from .sparse_lists import OUTFILE
from .sparse_live import FINAL, PRIMARY, TABLE, schedule
from .veto_views import arrays, save

HITS = OUT / "sparse-live-hits.npz"


def ledger():
    check_seals(
        "SPARSE-LIVE-DELIVERIES",
        "SPARSE-LIVE-CODE",
        "SPARSE-LIVE-PLAN",
        "SPARSE-LIVE-PILOT",
        "SPARSE-LIVE-GRADE-CODE",
        "SPARSE-LISTS",
        "SPARSE-WRITE",
        "SPARSE-CORE",
        "SPARSE-CHOICE",
        "DEFER-LIVE-GRADE-CODE",
        "DEFER-LIVE-CODE",
    )
    system = schedule()
    names = list(system)
    spine = catalog("test")
    receipt = records(TABLE + "device")[0]
    check(receipt["sha"] == digest(FINAL) and int(receipt["archive"]) == FINAL.stat().st_size)
    check(receipt["primary"] == PRIMARY and int(receipt["books"]) == len(spine) == 60)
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
        and len(proofs) == len(cert) == 180
        and len(logs) == 60
    )
    previous = {r["book"]: r for r in records("sparse_write")}
    for (m, sequence), log in zip(orders(spine, system), logs, strict=True):
        check(m["book"] == log["book"] and m["input"] == log["input"])
        original = previous[m["book"]]
        check(original["sha"] == log["source"] and original["seconds"] == log["encoding"])
        for j, k in enumerate(sequence):
            check(int(lookup[m["book"], k]["order"]) == j)
    ranks = arrays(OUTFILE)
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
            if mode == "dense":
                check(int(stats["question_tokens"]) > 0 and np.array_equal(x[j], x[0]))
            else:
                index = ranks["names"].tolist().index(mode)
                check(np.array_equal(x[j], ranks["ids"][h, :, index]))
                check(
                    float(stats["encode"])
                    == int(stats["question_tokens"])
                    == int(stats["question_padded"])
                    == 0
                )
            if key == PRIMARY or (mode != "dense" and rule.family != "fixed"):
                check(cert[k, key] == 30)
            for i, c in zip(*np.nonzero(item["history"]), strict=True):
                address = (i, x[j, i, c])
                price = tuple(item["work"][i, c])
                check(seen.setdefault(address, price) == price)
    return data, names, lookup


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
