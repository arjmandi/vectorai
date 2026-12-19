"""Assemble the 33 fixed contrasts from the two independent numerical passes."""

import sys
from time import perf_counter as clock

import numpy as np

from src.response_audit import (
    BOOKS,
    CONTROLS,
    HOME,
    SOURCES,
    WRITE,
    address,
    check,
    pool,
    responses,
    stamp,
)
from src.response_cross import (
    ALL,
    budget,
    compare,
    direction,
    forecast,
    key,
    menu,
    rates,
    verify_shared,
)
from src.tulip import digest
from src.velocity_store import check_seals

from .response_full_run import HOME_FULL, open_result, validate
from .response_io import emit, rows, save, tables
from .response_read import fetch, heads


def original(b, pin, book):
    q = {s: [] for s in ("primary", "second")}
    p = {s: [] for s in q}
    for h in range(12):
        info, data = open_result(b, h, pin)
        check({k: str(v) for k, v in info.items()} == book[b, h])
        for s in q:
            q[s].append(data[s + "_question"])
            p[s].append(data[s + "_paragraph"])
    positions = int(book[b, 0]["positions"])
    return {s: (np.hstack(p[s]), np.hstack(q[s])) for s in q}, positions


def frozen(b):
    meta = next(r for r in rows("response_predictions") if int(r["book"]) == b)
    path = HOME / f"{b}_forecast.npz"
    check(digest(path) == meta["sha"])
    with np.load(path, allow_pickle=False) as z:
        old = dict(z)
    check(stamp(old) == meta["predictions"])
    return old


def small(b, inv, table):
    ask = fetch(b, "ask", inv)
    words = fetch(b, "lengths", inv)["words"]
    recorded = {
        (r["writer"], r["solver"]): r["response_sha"]
        for r in rows("response_read")
        if int(r["book"]) == b
    }
    p, q, code = {}, {}, {}
    for w in CONTROLS:
        q[w] = pool(ask[w], ask["ptr"])
    for w in SOURCES:
        state = heads(fetch(b, w, inv))
        read = responses(ask["q"], ask["ptr"], state, table, WRITE)
        for t in WRITE:
            check(stamp({"result": read.means[t]}) == recorded[w, t])
            q[key(w, t)] = read.means[t]
    for k in q:
        p[k] = fetch(b, k + "_means", inv)["value"].astype("d")
        code[k] = fetch(b, k + "_packed", inv)["code"]
    return p, q, code, words, len(ask["q"])


def diagnostics(b, p, q, code, rot):
    for k in p:
        yield dict(book=b, method=k, part="direction", n=len(p[k]), **direction(p[k], code[k], rot))
        for name, rows0 in (("paragraph", p), ("question", q)):
            reference = rows0[k] if k in CONTROLS else rows0[ALL]
            yield dict(
                book=b,
                method=k,
                part=name,
                n=len(reference),
                distinct=0,
                **compare(reference, rows0[k]),
            )


def summaries(raw):
    keys = ("total", "common", "within", "total_error", "common_error", "within_error")
    for mode, name in sorted(set((r["method"], r["part"]) for r in raw)):
        block = [r for r in raw if r["method"] == mode and r["part"] == name]
        check(tuple(x["book"] for x in block) == BOOKS)
        agg = {k: sum(r[k] for r in block) for k in keys}
        yield dict(
            method=mode,
            part=name,
            n=sum(r["n"] for r in block),
            distinct=sum(r["distinct"] for r in block),
            **agg,
            **rates(agg),
        )


def one(b, core, inv, table, act):
    start = clock()
    p, q, code, words, tokens = small(b, inv, table)
    rot = table["rotation"]
    old = frozen(b)
    proposed = {}
    codes = {}
    times = []
    checks = []
    stats = []
    actual, positions = core
    for s, (source, question) in actual.items():
        check(source.shape == (len(words), 384) and question.shape == q["hidden"].shape)
        p[ALL] = source
        q[ALL] = question
        codes[s] = code[ALL] = address(source, rot)
        fresh = clock()
        proposed[s] = forecast(p, q, code, rot, words)
        stop = clock()
        check_old = verify_shared(proposed[s], old)
        check(check_old["shared"] == 48)
        checks.append(dict(book=b, version=s, **check_old))
        if s == "primary":
            stats = list(diagnostics(b, p, q, code, rot))
        times.append(
            dict(
                book=b,
                version=s,
                prepare_s=fresh - start,
                forecast_s=stop - fresh,
                check_s=clock() - stop,
            )
        )
        print(act, b, s, check_old, round(clock() - start, 3), flush=True)
        start = clock()
    check(np.array_equal(codes["primary"], codes["second"]), b, "different addresses")
    current = proposed["primary"]
    both = verify_shared(current, proposed["second"])
    check(both["shared"] == len(menu()) and stamp(current) == stamp(proposed["second"]))
    checks.append(dict(book=b, version="combined", **both))
    price = [
        dict(book=b, record=m.name(), **budget(m, positions, tokens, len(words))) for m in menu()
    ]
    dst = HOME_FULL / f"{b}_forecast.npz"
    if act != "pilot":
        save(dst, current, act)
    receipt = dict(
        book=b,
        questions=len(q[ALL]),
        paragraphs=len(words),
        readers=len(menu()),
        paid=int(words.sum()),
        address=stamp({"code": code[ALL]}),
        predictions=stamp(current),
        sha=digest(dst) if act != "pilot" else "",
    )
    return receipt, checks, stats, price, times


def run(act):
    check(act in ("export", "verify"))
    pin = validate()
    check_seals(
        "RESPONSE-FULL-TEACHER",
        "RESPONSE-FULL-CROSS-PLAN",
        "RESPONSE-FULL-DISPLAY-CODE",
        "RESPONSE-AUDIT-CORE",
        "RESPONSE-AUDIT-TABLES",
        "RESPONSE-READ-CODE",
        "RESPONSE-REWRITE",
        "RESPONSE-REPLAY",
    )
    if act == "verify":
        check_seals("RESPONSE-FULL-DISPLAY")
    inv = {(int(x["book"]), x["label"]): x for x in rows("response_files")}
    book = {(int(x["book"]), int(x["head"])): x for x in rows("response_full_teacher")}
    check(len(book) == 48 and len(inv) == 112)
    table = tables()
    outputs, comparison, raw, prices, timing = [], [], [], [], []
    for b in BOOKS:
        item, verify, stats, price, costs = one(b, original(b, pin, book), inv, table, act)
        outputs.append(item)
        comparison.extend(verify)
        raw.extend(stats)
        prices.extend(price)
        timing.extend(costs)
    check(sum(r["questions"] for r in outputs) == 406)
    for k, data in (
        ("predictions", outputs),
        ("forecast_check", comparison),
        ("energy", raw),
        ("pooled", list(summaries(raw))),
        ("components", prices),
    ):
        emit("full_" + k, data, act)
    emit("full_runtime_" + act, timing, "export")


if __name__ == "__main__":
    run(sys.argv[1])
