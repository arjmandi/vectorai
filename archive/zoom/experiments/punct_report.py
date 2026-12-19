"""Recreate the earlier enumeration from punctuation and region lengths only."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.guten_clauses import CAP, Library
from src.punct import Packed
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .punct import FILE, ORDER, REPEATS, SHUFFLE, Pages, demands, retrieve, same, scan, sign
from .reader_replay import records
from .sparse_live import FINAL, PRIMARY
from .veto_views import arrays


def reference(s, bits):
    """Independent end-first reconstruction. No call to the native enumerator."""

    def plane(x):
        return np.unpackbits(x.astype("<u8", order="C", copy=True).view("u1"), bitorder="little")[
            : s.n + 1
        ]

    code = (plane(bits[:, 0]) + 2 * plane(bits[:, 1])).astype("i1")
    check((code[s.ptr] == 3).all())
    code[s.ptr] = 4
    br = np.flatnonzero(code)
    end = br[1:]
    start = s.ptr[np.searchsorted(s.ptr, end - 1, "right") - 1]
    lo = np.searchsorted(br, np.maximum(start, end - CAP))
    size = 1 + np.arange(len(end)) - lo
    b = np.repeat(end, size)
    a = br[np.arange(len(b)) + np.repeat(lo - size.cumsum() + size, size)]
    a = np.concatenate((a, s.left))
    b = np.concatenate((b, s.right))
    core = s.right.searchsorted((a + b - 1) // 2, side="right")
    z = np.lexsort((b, a, core))
    keep = np.r_[True, (np.diff(a[z]) != 0) | (np.diff(b[z]) != 0)]
    sel = z[keep]
    counts = np.bincount(core[sel], minlength=len(s.left))
    return Library(
        np.stack((a[sel], b[sel]), axis=1).astype("i4"),
        np.cumsum(np.r_[0, counts], dtype="i4"),
        code,
        (code >= 3).cumsum(dtype="i4"),
        (code > 0).cumsum(dtype="i4"),
    )


def reconstruction():
    check_seals(
        "PUNCT-CODES",
        "PUNCT-PLAN",
        "PUNCT-CODE",
        "PUNCT-REPORT-CODE",
        "GUTEN-DATA",
        "SPARSE-LIVE-DELIVERIES",
        "SPARSE-LIVE-REPORT",
    )
    table = records("punct_books")
    data = arrays(FILE)
    spine = catalog()
    calls = arrays(FINAL)
    check(
        len(spine) == len(table) == 100 and data["book"].tolist() == [int(m["book"]) for m in spine]
    )
    for key, name in (("boundaries", "length"), ("offset", "bits")):
        v = data[key]
        check(len(v) == 101 and v[0] == 0 and v[-1] == len(data[name]) and (np.diff(v) > 0).all())
    logs = []
    for i, (m, r) in enumerate(zip(spine, table, strict=True)):
        check(r["book"] == m["book"] and r["input"] == m["input"] and r["split"] == m["split"])
        check(r["first"] == SHUFFLE[i % len(SHUFFLE)][0])
        a, b = data["boundaries"][i : i + 2]
        c, d = data["offset"][i : i + 2]
        s = Pages.make(data["length"][a:b])
        check(
            s.n == int(r["words"]) == int(m["words"])
            and b - a == int(m["passages"]) == int(r["passages"])
        )
        check(len(s.left) == int(r["regions"]))
        bits = data["bits"][c:d]
        packed = Packed.restore(s, bits)
        full = reference(s, bits)
        check(packed.bytes == int(r["packed_bytes"]) and full.bytes == int(r["eager_bytes"]))
        check((s.n + 1) * 9 == int(r["stream_bytes"]))
        check(
            len(full.spans) == int(r["phrases"])
            and np.count_nonzero(full.levels) == int(r["breaks"])
        )
        expected = scan(s, full)
        same(expected, scan(s, packed))
        check(sign(expected) == r["digest"])
        if m["split"] == "test":
            groups = list(demands(calls, len(s.left), m["book"], PRIMARY))
            n = sum(len(v[-1]) for v in groups)
            count = sum(len(retrieve(packed, v[-1])[1]) for v in groups)
            check(
                len(groups) == int(r["calls"])
                and n == int(r["requests"])
                and count == int(r["spans"])
            )
            other = demands(calls, len(s.left), m["book"], "product.initial_1_8_12")
            times = terms = 0
            for _, _, _, ids in other:
                times += len(ids)
                terms += len(retrieve(packed, ids)[1])
            check(times == int(r["features"]) and terms == int(r["terms"]))
        logs.append(
            dict(
                book=m["book"],
                positions=s.n + 1,
                blocks=d - c,
                candidate_rows=len(full.spans),
                digest=r["digest"],
            )
        )
    return logs


def report():
    table = records("punct_books")
    log = records("punct_visits")
    prior = {r["book"]: r for r in records("sparse_live_books")}
    samples = {(r["book"], r["method"], int(r["rep"])): float(r["seconds"]) for r in log}
    check(len(samples) == len(log) == 60 * 3 * REPEATS and min(samples.values()) > 0)
    for book in prior:
        for mode in ORDER:
            check(
                sorted(int(r["slot"]) for r in log if r["book"] == book and r["method"] == mode)
                == list(range(3))
            )
    summary = []
    for k in ("test", "all"):
        t = [r for r in table if k == "all" or k == r["split"]]

        def total(key, group=t):
            return sum(int(r[key]) for r in group)

        basic = dict(
            split=k,
            books=len(t),
            **{
                u: total(u)
                for u in (
                    "words",
                    "passages",
                    "regions",
                    "phrases",
                    "breaks",
                    "calls",
                    "requests",
                    "spans",
                    "features",
                    "terms",
                    "entries",
                )
            },
        )
        other = None
        if k == "test":
            check(total("eager_bytes") == total("library", prior.values()))
            other = sum(
                total(u, prior.values()) for u in ("text", "dictionary", "offsets", "vectors")
            )
        for mode in ORDER:
            size = total(mode + "_bytes")
            write_time = sum(float(r[mode + "_seconds"]) for r in t)
            if k == "test":
                visits = sum(
                    float(np.median([samples[r["book"], mode, j] for j in range(REPEATS)]))
                    for r in t
                )
                first_batch = visits + write_time
            else:
                visits = first_batch = None
            summary.append(
                dict(
                    **basic,
                    method=mode,
                    bytes=size,
                    compressed=total(mode + "_zlib"),
                    saved=total("eager_bytes") - size,
                    ratio=total("eager_bytes") / size,
                    elapsed=write_time,
                    visit=visits,
                    combined=first_batch,
                    rest=other,
                    whole=other + size if other else None,
                    whole_ratio=(total("eager_bytes") + other) / (size + other) if other else None,
                )
            )
    return summary


def run(verify):
    if verify:
        check_seals("PUNCT-REPORT")
    for name, rows in (("punct_reconstruction", reconstruction()), ("punct_summary", report())):
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, rows)
        check(
            records(name)
            == [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
        )
        print("verified", name, len(rows), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
