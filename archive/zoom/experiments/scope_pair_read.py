"""Two ungraded computations per method. Keep sufficient statistics, no source text."""

import json
import sys
import time

import numpy as np

from src.scope_pair import (
    HOME,
    QUESTIONS,
    ROOT,
    SOLVERS,
    TIMES,
    WRITERS,
    check,
    emit,
    encoded,
    lock,
    paths,
    read,
    save,
    sha,
    stamp,
)
from src.scope_pair_compact import (
    ENERGY,
    READERS,
    SIDES,
    choose,
    compact,
    controls,
    local,
    mismatch,
    statistics,
)
from src.scope_pair_teacher import Layout, Raw, blind, literal, separated
from src.tangent import Memory

from .response_io import tables

REQUIRED = (
    "SCOPE-PAIR-PLAN",
    "SCOPE-PAIR-INPUT",
    "SCOPE-PAIR-TEXTS",
    "SCOPE-PAIR-ENCODED",
    "SCOPE-PAIR-FIT-CODE",
    "SCOPE-PAIR-WRITTEN",
    "SCOPE-PAIR-READ-PLAN",
    "SCOPE-PAIR-READ-CODE",
    "RESPONSE-AUDIT-TABLES",
)


def code():
    return stamp(
        {r: np.frombuffer((ROOT / (r + ".sha256")).read_bytes(), dtype=np.uint8) for r in REQUIRED}
    )


def records(h):
    stored = []
    for part in ("a", "b"):
        item = next(r for r in read("fits") if r["part"] == part and int(r["head"]) == h)
        path = HOME / f"fit-{part}-{h:02d}.npz"
        check(item["sha"] == sha(path))
        with np.load(path, allow_pickle=False) as f:
            a = dict(f)
        check(stamp(a) == item["digest"] and len(a) == 3 * len(WRITERS))
        result = {}
        for writer in WRITERS:
            m = Memory(*(a[writer + "_" + k] for k in ("k", "b", "v")))
            check(m.size == 33280 and m.k.shape == m.v.shape == (256, 32))
            result[writer] = m.cast("d")
        stored.append(result)
    return {k: [item[k] for item in stored] for k in WRITERS}


def owner():
    _, p = paths()
    check(read("inputs")[0]["private"] == sha(p))
    with np.load(p, allow_pickle=False) as a:
        return a["owner"]


def other_mean(layout, array):
    """Separate accumulation in question order."""
    out = np.empty((*array.shape[:-1], 4 * layout.n))
    for j, k in enumerate(layout.order):
        i, e = layout.positions[j : j + 2]
        out[..., k] = np.mean(array[..., i:e], axis=-1)
    return out.reshape(*array.shape[:-1], layout.n, 4)


def two(q, layout, docs, sizes, tab, h, key):
    t0 = time.perf_counter()
    first = compact(q, layout.plain, docs, sizes, tab, 256, False)
    t1 = time.perf_counter()
    second = compact(q, layout.plain, docs, sizes, tab, 192, True)
    t2 = time.perf_counter()
    info = dict(
        head=h, method=key, seconds=t1 - t0, second_seconds=t2 - t1, **mismatch(first, second)
    )
    return first, other_mean(layout, second.z), info


def calculate(q, layout, docs, store, bank, h):
    t0 = time.perf_counter()
    ref = blind(q, layout.plain, docs)
    t1 = time.perf_counter()
    mapping = layout.owner(owner())
    split = separated(q, layout.plain, docs, mapping)
    t2 = time.perf_counter()
    replica = choose(split)
    info = [
        dict(
            head=h,
            method="exact",
            seconds=t1 - t0,
            second_seconds=t2 - t1,
            **mismatch(ref, replica),
        )
    ]
    rows = np.unique(
        np.r_[
            0,
            layout.plain - 1,
            layout.plain,
            len(q) - 1,
            np.linspace(0, len(q) - 1, 13).round().astype(int),
        ]
    )
    fact = literal(q, mapping, docs, split, layout.plain, rows)
    t3 = time.perf_counter()
    isolated = local(split)
    print("full", h, round(t1 - t0, 2), round(t2 - t1, 2), flush=True)
    stats = []
    forecasts = []
    differences = []

    def add(name, out, again, direct):
        check(name == READERS[len(stats)])
        primary = layout.prompts(out.z)
        check(primary.shape == again.shape == (len(TIMES), 2, layout.n, 4))
        check(np.max(abs(primary - again)) < 1.0e-8)
        forecasts.append(primary)
        differences.append(again - primary)
        stats.append(statistics(layout, ref, isolated, out, direct))

    add("exact", ref, other_mean(layout, replica.z), ref)
    for name, pred in (
        ("isolated", isolated),
        ("a_only", choose(split, *SIDES[1])),
        ("b_only", choose(split, *SIDES[2])),
    ):
        add(name, pred, other_mean(layout, pred.z), pred)
    del replica, split, pred
    sizes = tuple(map(len, docs))
    for writer in WRITERS:
        for solver in SOLVERS:
            key = f"{writer}@{solver}"
            tab = None if solver == "direct" else bank[solver]
            pred, again, timing = two(q, layout, store[writer], sizes, tab, h, key)
            if solver == "direct":
                direct = pred
            add(key, pred, again, direct)
            info.append(timing)
            del pred
        del direct
        print("compact", h, writer, round(time.perf_counter() - t3, 2), flush=True)
    check(len(stats) == len(READERS))
    n, p = int(len(q)), layout.plain
    meta = dict(
        head=h,
        plain=p,
        prompts=n,
        source_a=sizes[0],
        source_b=sizes[1],
        original_products=n * sum(sizes),
        original_value_pairs=p * sum(sizes),
        compact_products_per_reader=2 * n * 256,
        **fact,
        literal_seconds=t3 - t2,
    )
    return (
        dict(
            stats=np.array(stats), forecasts=np.array(forecasts), differences=np.array(differences)
        ),
        info,
        meta,
    )


def expected(data):
    check(set(data) == {"stats", "forecasts", "differences"})
    for k, x in data.items():
        tail = (2, len(ENERGY), QUESTIONS) if k == "stats" else (2, QUESTIONS, 4)
        check(
            x.shape == (len(READERS), len(TIMES), *tail)
            and x.dtype == np.float64
            and np.isfinite(x).all()
        )
    check(np.max(abs(data["differences"])) < 1.0e-8)
    x = data["stats"]
    check(np.all(x[0, :, :, 1] == 0.0) and np.all(x[1, :, :, 6] == 0.0))
    check(np.array_equal(x[:, :, :, 2], np.broadcast_to(x[0, :, :, 2], x[:, :, :, 2].shape)))
    check((x[:, :, :, [0, 1, 2, 3, 4, 6, 8, 9]] >= 0).all())


def paths_for(h):
    return HOME / f"observation-{h:02d}.npz", HOME / f"observation-{h:02d}.json"


def accept(h, code_tag):
    dst, mark = paths_for(h)
    record = json.loads(mark.read_bytes())
    meta = record["meta"]
    check(meta["head"] == h and meta["code"] == code_tag and sha(dst) == meta["sha"])
    with np.load(dst, allow_pickle=False) as z:
        a = dict(z)
    check(stamp(a) == meta["digest"])
    expected(a)
    check(len(record["time"]) == 1 + len(WRITERS) * len(SOLVERS))
    for row in record["time"]:
        check(row["head"] == h and max(row["max_y"], row["max_z"]) < 1.0e-8)
    return a, record


def process(h, fresh, mode, code_tag):
    dst, mark = paths_for(h)
    if mode == "export" and not mark.exists():
        t0 = time.perf_counter()
        q, layout, docs, store, bank = fresh(h)
        data, info, meta = calculate(q, layout, docs, store, bank, h)
        expected(data)
        save(dst, data, mode)
        meta.update(
            code=code_tag, sha=sha(dst), digest=stamp(data), work_seconds=time.perf_counter() - t0
        )
        record = dict(meta=meta, time=info)
        with mark.open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False)
        del data
    a, record = accept(h, code_tag)
    print(mode, h, record["meta"]["digest"][:12], flush=True)
    return record


def control(q, docs, mode):
    f = HOME / "similarity.npz"
    p = HOME / "similarity.json"
    if mode == "export" and not p.exists():
        t = time.perf_counter()
        a = controls(q["hidden"], docs)
        u = time.perf_counter()
        b = controls(q["hidden"], docs, True)
        v = time.perf_counter()
        diff = np.max(abs(a - b))
        check(diff < 1.0e-8)
        data = dict(first=a, second=b)
        save(f, data, mode)
        row = dict(
            sha=sha(f),
            digest=stamp(data),
            max_diff=diff,
            seconds=u - t,
            second_seconds=v - u,
            mean_bytes=docs[0]["centroid"].nbytes,
            nearest_bytes=docs[0]["hidden"].nbytes,
        )
        with p.open("x") as dest:
            json.dump(row, dest, sort_keys=True, allow_nan=False)
    r = json.loads(p.read_bytes())
    check(r["sha"] == sha(f))
    with np.load(f, allow_pickle=False) as z:
        check(stamp(dict(z)) == r["digest"] and np.max(np.abs(z["first"] - z["second"])) < 1.0e-8)
    emit("similarity", [r], mode)


def run(mode):
    check(mode in ("export", "verify"))
    lock(*REQUIRED)
    code_tag = code()
    bank = tables()
    docs = [encoded(k) for k in ("a", "b")]
    queries = encoded("queries")
    layout = Layout.queries(queries["ptr"])
    check(layout.n == QUESTIONS)

    def fresh(h):
        def sub(x):
            return np.ascontiguousarray(x[:, h * 32 : (h + 1) * 32], dtype="d")

        raw = [Raw(sub(doc["k"]), sub(doc["v"]), doc["ptr"]) for doc in docs]
        return sub(queries["q"])[layout.index], layout, raw, records(h), bank

    items = [process(h, fresh, mode, code_tag) for h in range(12)]
    emit("observations", [r["meta"] for r in items], mode)
    emit("observation_time", [item for r in items for item in r["time"]], mode)
    control(queries, docs, mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
