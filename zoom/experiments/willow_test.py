"""Reversible codes and measured selective access on the frozen eight-cell queries."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.grove import CELLS
from src.grove_code import scores
from src.guten import check
from src.native import extension
from src.velocity_store import check_seals
from src.willow import BOUNDS, END, METHODS, START, check_raw, request
from src.willow_check import certificate

from .common import write
from .guten_data import catalog
from .veto_views import save
from .willow_capture import context, read, sources
from .willow_fit import inventory, restore

SEED = 201244
KEYS = [(k, b) for k in METHODS for b in BOUNDS]
NAMES = ["direct", "vector"] + [".".join(a) for a in KEYS]
TIMES = 3
DEST = OUT / "willow-test.npz"


def order():
    rng = np.random.default_rng(SEED)
    # A randomized Latin square in each block. Every implementation sees
    # every slot once in each block of 12 books for a given repeat.
    out = np.empty((60, TIMES, len(NAMES)), dtype="i4")
    for j in range(TIMES):
        for base in range(0, 60, len(NAMES)):
            perm = rng.permutation(len(NAMES))
            for i, shift in enumerate(rng.permutation(len(NAMES))):
                out[base + i, j] = np.roll(perm, shift)
    return out


def measure(n, m, info, data, books, arrivals):
    a, item = read(m, info)
    q, idx, _ = context(m, data)
    q, idx = request(q, idx, len(a))
    raw = check_raw(a)
    k = m["book"]
    ctrl = scores(a[idx], q).argmax(-1).astype("u1")
    check(int(ctrl.sum()) == int(item["choices"]) and int((ctrl == 0).sum()) == int(item["first"]))
    scan = extension("willow").Scan(raw)
    banks = {}
    length = []
    audit = []
    sizes = []
    depth = []
    winners = []
    picked = n % len(q)
    for key, code in books.items():
        t = clock()
        bank = code.encode(a)
        end = clock()
        restored = bank.recover()
        check(np.array_equal(raw, restored))
        restored_time = clock() - end
        size = bank.size()
        suffix = code.tail_bytes(a).reshape(-1, CELLS)
        check(size["suffix"] == suffix.sum() and size["head"] == a.size * END // 8)
        check(
            size["norm"] == suffix.size * 4
            and size["offsets"] == (0 if code.fixed else 4 * suffix.size)
        )
        check(size["bounds"] == suffix.size * 2 * (END - START + 1))
        sizes.append(
            dict(
                book=k,
                mode=key,
                cells=suffix.size,
                raw=raw.nbytes,
                restored=restored.size,
                write=end - t,
                read=restored_time,
                min_tail=int(suffix.min()),
                max_tail=int(suffix.max()),
                **size,
            )
        )
        # One request per book is independently reconstructed. Verification
        # can inspect all vectors. The timed search cannot access the raw matrix.
        same, d, rows = certificate(code, a[idx[[picked]]], q[[picked]])
        check(np.array_equal(same[0], ctrl[picked]))
        for r in rows:
            audit.append(dict(book=k, mode=key, question=picked, **r))
        banks[key] = bank
        length.append(suffix[idx].astype("u2"))
        for cap in BOUNDS:
            chosen, levels = bank.search(q, idx, cap == "cap")
            check(np.array_equal(ctrl, chosen))
            check(np.array_equal(levels[picked], d[cap][0]))
            winners.append(chosen)
            depth.append(levels)
    val = []
    for fast in (False, True):
        v = scan.search(q, idx, fast)
        if not fast:
            check(np.array_equal(v, ctrl))
        val.append(v)
    winners = val + winners
    logs = []
    for j, ranks in enumerate(arrivals):
        for slot, h in enumerate(ranks):
            if h < 2:
                fast = bool(h == 1)
                t = clock()
                answer = scan.search(q, idx, fast)
                elapsed = clock() - t
            else:
                key, bound = KEYS[h - 2]
                bank = banks[key]
                cap = bound == "cap"
                t = clock()
                answer, stages = bank.search(q, idx, cap)
                elapsed = clock() - t
                check(np.array_equal(stages, depth[h - 2]))
            check(elapsed > 0 and np.array_equal(answer, winners[h]))
            logs.append(
                dict(
                    book=k,
                    rep=j,
                    slot=slot,
                    method=NAMES[h],
                    seconds=elapsed,
                    differing=int((answer != ctrl).sum()),
                )
            )
    out = dict(
        depth=np.stack(depth), winner=np.stack(winners), suffix=np.stack(length), oracle=ctrl
    )
    return out, sizes, audit, logs


def run(pilot):
    check_seals(
        "WILLOW-TEST-PLAN",
        "WILLOW-TEST-CODE",
        "WILLOW-CORE",
        "WILLOW-FIT",
        "WILLOW-FIT-CODE",
        "WILLOW-CAPTURE",
        "WILLOW-CAPTURE-CODE",
        "GROVE-CORE",
        "GROVE-CAPTURE",
        "POOL-WRITE",
        "POOL-LISTS",
        "GUTEN-DATA",
    )
    if not pilot:
        check_seals("WILLOW-TEST-PILOT")
    tag = "willow_trial" if pilot else "willow_test"
    keys = ("packs", "audit", "times")
    check(all(not (RESULTS / (tag + "_" + s + ".csv")).exists() for s in keys))
    check(not DEST.exists())
    info = inventory()
    group = restore()
    dataset = sources()
    seq = order()
    take = [catalog("train")[0]] if pilot else catalog("test")
    logs = {s: [] for s in keys}
    items = []
    start = clock()
    for i, m in enumerate(take):
        out, *parts = measure(i, m, info[m["book"]], dataset, group, seq[i])
        items.append(out)
        for k, r in zip(keys, parts, strict=True):
            logs[k].extend(r)
        print(
            "checked",
            i + 1,
            m["book"],
            int(out["oracle"].sum()),
            int((out["winner"] != out["oracle"]).sum()),
            round(clock() - start, 2),
            flush=True,
        )
    if not pilot:
        arrays = {s: np.stack([v[s] for v in items]) for s in items[0]}
        arrays.update(books=np.array([int(m["book"]) for m in take], "i4"), methods=np.array(NAMES))
        save(False, DEST, arrays)
    for k, r in logs.items():
        write(tag + "_" + k, r)
    print("verified", len(items), len(logs["times"]))


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    run(sys.argv[1] == "pilot")
