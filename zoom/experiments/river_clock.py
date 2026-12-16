"""Write the static record from scratch and issue one answer at a time."""

import json
import sys
import time

import numpy as np

from src.coincidence import positional
from src.coincident_reader import PositionBook
from src.coincident_text import Words, expanded
from src.data import CACHE
from src.edge_data import digest
from src.last_service import WARM
from src.library_search import MiniBook
from src.native import extension
from src.rapid_service import CLOCKS, DIMS, VARIABLE
from src.river_service import (
    LAYERS,
    SOURCES,
    Reader,
    compile_tree,
    direct,
    encode,
    fast,
    fields,
    issues,
    observed,
    options,
)
from src.role_features import summarize
from src.source_query import heat_dict
from src.vertex_data import text, titles
from src.vertex_study import verify

from .common import write
from .rapid_training import check
from .river_val import chosen, read
from .role_fit import restore
from .swift_score import Index

HOME = CACHE / "river"


def competitors():
    verify("RAPID-CHOICE.sha256")
    row = next(r for r in read("rapid_choices") if r["family"] == "adaptive")
    rival = next(p for p in VARIABLE if p.name == row["name"])
    width, v = chosen()
    return width, options(v, rival), v[0]


def verify_all(group):
    check(group)
    for name in (
        "COINCIDENCE_PARAMETERS",
        "COINCIDENCE_FIT",
        "RIVER-PLAN",
        "RIVER-MATH",
        "RIVER-SERVICE",
        "RAPID-READ",
        "ROLES-LEARN",
        "ROLES-FEATURES",
        "ROLES-TREES",
    ):
        verify(name + ".sha256")


def sparse_bytes(x):
    return sum(a.nbytes for a in (x.indptr, x.data, x.indices))


def host(docs, tables):
    start = time.perf_counter()
    base = MiniBook.build(docs, {})
    base.bank["sse"] = tables["sse"].encode(docs)
    table = expanded(tables["shimmer"], docs)
    f = heat_dict(base.bank["sse"])
    plain = PositionBook(base, table=table, filters=f)
    middle = time.perf_counter()
    bank = Words.compile(base, docs)
    plain.positional = positional(bank)
    end = time.perf_counter()
    # Numeric payload and uncompressed UTF-8 vocabulary with an offset per term.
    basic = (
        sum(sparse_bytes(x) for x in base.saved.values())
        + sum(len(k.encode()) + 4 for idx in base.vocab for k in idx)
        + base.words.nbytes
        + base.bank["sse"].nbytes
        + sparse_bytes(table)
        + f.nbytes
    )
    return plain, dict(
        first_stage=middle - start,
        pairs=end - middle,
        first_bytes=basic,
        pair_bytes=bank.idx.nbytes + bank.ptr.nbytes + bank.weights.nbytes,
    )


def setup():
    from .rapid_clock import prepare

    early = prepare()
    for name in ("river", "quick_book", "coincidence"):
        extension(name)
    start = time.perf_counter()
    writer = Index(SOURCES)
    loaded = time.perf_counter()
    old = restore()
    trees = {k: old[k] for k in ("refit", "faces_local", *LAYERS)} | writer.models
    done = time.perf_counter()
    native = {k: compile_tree(model) for k, model in trees.items()}
    end = time.perf_counter()
    layers = sum(x.nbytes for t in writer.tables.values() for x in t.layers.values())
    hw = dict(
        **early[-1],
        index_s=loaded - start,
        previous_s=done - loaded,
        compile_s=end - done,
        shared_table=layers,
        **{"forest_" + k: f.bytes for k, f in native.items()},
    )
    return early, writer.tables, trees, native, hw


def check_pilot(app, questions):
    rows = []
    for i, s in enumerate(questions):
        q = encode(app.tables, s, False)
        base = encode(app.tables, s, True)
        np.testing.assert_allclose(q["sse"], base["sse"], rtol=2e-6, atol=1e-6)
        np.testing.assert_array_equal(q["gloss"].indices, base["gloss"].indices)
        np.testing.assert_allclose(q["gloss"].data, base["gloss"].data, rtol=2e-6, atol=1e-6)
        h = app.host.request([s], q, True)
        p = h.panel("combined", "pairs")
        raw = np.ascontiguousarray(p.features("pairs"), "f")
        old = app.host.request([s], base, True).panel("combined", "pairs")
        lookup = np.sort(old.ids, axis=1)
        input_change = int(np.sum(np.sort(p.ids, axis=1) != lookup))
        z = app.early.tokenize.single(s)
        a = app.early.ask["faces"](z)[0]
        u = fields(app.early.prepared["faces"], a, p.ids[0])
        small = observed(u, z[0])
        expected = summarize(z[0], u).layer("local").T
        np.testing.assert_allclose(small, expected, rtol=2e-6, atol=6e-7)
        data = {
            "direct": p.features("direct"),
            "pairs": raw,
            "refit": raw,
            "faces_local": np.vstack((raw, small)),
        }
        for k in LAYERS:
            w = k.split("_")[0]
            a = app.early.ask[w](z)[0]
            t = fields(app.early.prepared[w], a, p.ids[0])
            data[k] = np.vstack((raw, summarize(z[0], t).layer("relative").T))
        for k, design in data.items():
            first = direct(app.trees[k], design)
            second = fast(app.native[k], design)
            delta = np.max(np.abs(first - second))
            np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)
            rows.append(
                dict(
                    ordinal=i,
                    model=k,
                    rows=design.shape[1],
                    width=design.shape[0],
                    input_change=input_change,
                    max_query=np.max(np.abs(q["sse"] - base["sse"])),
                    max_extra=np.max(np.abs(small - expected)),
                    difference=delta,
                )
            )
    write("river_pilot_parity", rows)


def target(split, b):
    return HOME / f"{split}-{b}.npz"


def serve(b, split, ready, width, menu):
    from .rapid_clock import audit_tokens, reader

    early, tables, trees, native, _ = ready
    x = json.loads(text(b).read_bytes())
    docs, asks = x["docs"], x["questions"]
    initial, info = reader(b, docs, early)
    paid, more = host(docs, tables)
    app = Reader(initial, paid, width, tables, trees, native)
    if split == "pilot":
        asks = asks[:6]
        check_pilot(app, asks)
    info.update(**more, clipped_q=audit_tokens(initial, early[1], asks))
    params = tuple(menu.values())
    for method in params:
        app.reply(WARM, method).audit(docs)
    shape = 2, len(asks), len(params)
    keys = np.full((*shape, 8), 65535, "<u2")
    clocks = np.full((*shape, len(DIMS)), -1, "i8")
    for r, i, j, slot in issues(b, len(asks), len(params)):
        out = app.reply(asks[i], params[j])
        out.audit(docs)
        keys[r, i, j] = out.ids
        clocks[r, i, j] = [*out.elapsed, *out.charges, slot]
    np.testing.assert_array_equal(keys[0], keys[1])
    np.testing.assert_array_equal(
        clocks[0, ..., len(CLOCKS) : -1], clocks[1, ..., len(CLOCKS) : -1]
    )
    if keys.max() >= len(docs) or clocks.min() < 0:
        raise ArithmeticError("Incomplete panel")
    fn = target(split, b)
    tmp = fn.with_suffix(".stage.npz")
    np.savez_compressed(tmp, keys=keys[0], metrics=clocks, columns=DIMS, names=list(menu))
    tmp.replace(fn)
    record = dict(
        book=b,
        n=len(asks),
        calls=int(np.prod(shape)),
        seconds=clocks[..., 0].sum() * 1e-9,
        source=digest(text(b)),
        sha256=digest(fn),
    )
    return record, info


def main(split):
    if split not in ("pilot", "test"):
        raise ValueError("Check phase")
    HOME.mkdir(exist_ok=True, parents=True)
    verify_all("val" if split == "pilot" else "test")
    width, menu, _ = competitors()
    if split == "test":
        for tag in ("PILOT", "GRADE"):
            verify("RIVER-" + tag + ".sha256")
    ready = setup()
    calls, costs = [], []
    print(len(menu), ready[-1], flush=True)
    start = time.perf_counter()
    for b in (16,) if split == "pilot" else titles("test"):
        r, s = serve(b, split, ready, width, menu)
        calls.append(r)
        costs.append(s)
        print(
            split,
            b,
            r["calls"],
            round(r["seconds"], 4),
            round(time.perf_counter() - start, 3),
            flush=True,
        )
    for label, rows in (("costs", costs), ("calls", calls), ("hardware", [ready[-1]])):
        write(f"river_{split}_{label}", rows)


if __name__ == "__main__":
    main(sys.argv[1])
