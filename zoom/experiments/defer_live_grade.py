"""Independent checks of book order, bills and the committed words."""

import numpy as np

from src.data import OUT, RESULTS
from src.defer_service import OLD, schedule
from src.guten import check, nested
from src.guten_delivery import deliver, verify
from src.guten_service import signature
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .defer_live import FINAL, TABLE, orders
from .defer_val import choices
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import path, review
from .guten_live_grade import inspect_one
from .guten_marks import labels
from .reader_replay import records
from .veto_views import arrays, save

HITS = OUT / "defer-live-hits.npz"


def inspect_current(item, stats, policy):
    x = item["history"]
    w = item["work"]
    t = item["expanded"]
    n = len(x)
    check(int(stats["questions"]) == n and stats["method"] == policy.name)
    check(x.shape == t.shape == (n, 32) and w.shape == (n, 32, 2))
    check((x >= 0).all() and (w >= 0).all() and (t >= 0).all() and (t <= 32).all())
    check(((w > 0) == (x[..., None] > 0)).all() and (w[:, :, 0] >= w[:, :, 1]).all())
    check(int(stats["pairs"]) == (x > 0).sum() and x.max() == int(stats["rounds"]))
    check(
        int(stats["reply"]) == ((x > 0) & (t > 0)).sum()
        and int(stats["syntax"]) == ((x == 0) & (t > 0)).sum()
    )
    check([int(stats["tokens"]), int(stats["calls"])] == w.sum((0, 1)).tolist())
    check(
        int(stats["padded"]) >= int(stats["tokens"])
        and int(stats["batches"]) >= int(stats["rounds"])
    )
    check(int(stats["solves"]) == n + t.max(axis=1).sum() and t.max() == int(stats["waves"]))
    for s, a in zip(x, t, strict=True):
        paid = s[s > 0]
        check(policy.minimum <= len(paid) <= policy.maximum)
        check(np.array_equal(np.unique(a[a > 0]), np.arange(1, a.max() + 1)))
        if not len(paid):
            continue
        check(np.array_equal(np.unique(paid), np.arange(1, paid.max() + 1)))
        if policy.family in ("initial", "fixed"):
            check((paid == 1).all())
        if policy.family in ("next", "second"):
            check((paid == 1).sum() == policy.minimum)
        if policy.family == "next":
            check(paid.max() == 1 + len(paid) - policy.minimum)
        if policy.family == "second":
            check(paid.max() <= 2)


def ledger():
    check_seals(
        "DEFER-CORE",
        "DEFER-PLAN",
        "DEFER-VAL-CODE",
        "DEFER-LIVE-PLAN",
        "DEFER-LIVE-CODE",
        "DEFER-LIVE-PILOT",
        "DEFER-LIVE-DELIVERIES",
        "DEFER-LIVE-GRADE-CODE",
        "GUTEN-LIVE-GRADE-CODE",
        "GUTEN-LIVE-CODE",
    )
    settings, primary = choices()
    system = schedule(settings)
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
        data["starts"].shape == data["gain"].shape == (60, 15, 30, 3) and np.all(data["gain"] >= 0)
    )
    times = records(TABLE + "times")
    proofs = records(TABLE + "checks")
    logs = records(TABLE + "books")
    base = records(TABLE + "drift")
    lookup = {(r["book"], r["method"]): r for r in times}
    cert = {(r["book"], r["method"]): int(r["verified"]) for r in proofs}
    check(
        len(lookup) == len(times) == 900
        and len(proofs) == len(cert) == 300
        and len(base) == len(logs) == 60
    )
    drift = {row["book"]: row for row in base}
    check(len(drift) == 60)
    for (m, sequence), log in zip(orders(spine, system), logs, strict=True):
        check(m["book"] == log["book"] and m["input"] == log["input"])
        for j, k in enumerate(sequence):
            check(int(lookup[m["book"], k]["order"]) == j)
    f = names.index("bounded")
    for b, m in enumerate(spine):
        k = m["book"]
        x = data["ids"][b]
        check(
            (x == x[f]).all() and (x >= 0).all() and (np.diff(np.sort(x, axis=2), axis=2) > 0).all()
        )
        check(nested(data["starts"][b], int(m["words"])).all())
        for j, key in enumerate(names):
            stats = lookup[k, key]
            item = {t: a[b, j] for t, a in data.items()}
            if key in OLD:
                inspect_one(item, stats, key)
            else:
                inspect_current(item, stats, system[key])
            if j < 3 or key in ("fixed3", "fixed6"):
                check(cert[k, key] == 30)
            present = item["history"] > 0
            check(np.array_equal(item["work"][present], data["work"][b, f][present]))
            if key == "choose":
                d = drift[k]
                check(d["acquired"] == stats["pairs"] and int(d["certificates"]) == 30)
                for summary, values in (("displays", "starts"), ("scores", "gain")):
                    check(int(d[summary]) == (item[values] != data[values][b, f]).any(-1).sum())
        for t in (3, 6):
            a, c = names.index("fixed" + str(t)), names.index("prior" + str(t))
            for key in ("starts", "gain", "history", "work", "ids"):
                check(np.array_equal(data[key][b, a], data[key][b, c]))
            check(lookup[k, names[a]]["output"] == lookup[k, names[c]]["output"])
    return data, names, primary, lookup


def grade():
    check_seals("GUTEN-TEST-REPORT", "GUTEN-GRADE-CODE", "GUTEN-TEST-GRADES")
    check(not HITS.exists() and not (RESULTS / (TABLE + "screens.csv")).exists())
    z, names, _, lookup = ledger()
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
