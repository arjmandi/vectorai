"""Replay each charge using the inspected depths, independently of the vectors."""

import sys

import numpy as np

from src.data import RESULTS
from src.grove import CELLS, DIM
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals
from src.willow import END, METHODS, PRIMARY, START, ledger

from .common import write
from .defer_report import band, div
from .guten_data import catalog
from .reader_replay import records
from .veto_views import arrays
from .willow_capture import verify as check_capture
from .willow_fit import inventory, restore
from .willow_test import DEST, KEYS, NAMES, SEED, TIMES, order

DIRECT = 30 * 32 * CELLS * DIM * 2
PUBLIC = ("head", "bounds", "norm", "offsets", "suffix")
PICK = ".".join(PRIMARY)


def timing(book, repeat, logs, winners, oracle):
    check(repeat.shape == (TIMES, len(NAMES)))
    times = np.zeros(repeat.shape, "d")
    for j, a in enumerate(repeat):
        for slot, h in enumerate(a):
            k = (book, j, slot)
            row = logs[k]
            check(
                row["method"] == NAMES[h] and int(row["differing"]) == (winners[h] != oracle).sum()
            )
            times[j, h] = float(row["seconds"])
    check((times > 0).all() and np.isfinite(times).all())
    return np.median(times, axis=0), times.mean(0)


def load():
    check_seals(
        "WILLOW-TEST-PLAN",
        "WILLOW-TEST-CODE",
        "WILLOW-TEST",
        "WILLOW-REPORT-CODE",
        "WILLOW-CORE",
        "WILLOW-CAPTURE",
        "WILLOW-CAPTURE-CODE",
        "GROVE-CAPTURE",
        "GROVE-PRECISION",
        "DEFER-REPORT-CODE",
    )
    check_capture()
    local = arrays(DEST)
    data = catalog("test")
    check(len(data) == 60 and local["books"].tolist() == [int(m["book"]) for m in data])
    check(local["methods"].tolist() == NAMES and len(KEYS) == 10)
    depth, tail, win, oracle = (local[k] for k in ("depth", "suffix", "winner", "oracle"))
    check(depth.shape == (60, 10, 30, 32, CELLS) and tail.shape == (60, 5, 30, 32, CELLS))
    check(win.shape == (60, 12, 30, 32) and oracle.shape == (60, 30, 32))
    check(oracle.dtype == win.dtype == depth.dtype == np.uint8 and tail.dtype == np.uint16)
    check((win < CELLS).all() and (oracle < CELLS).all())
    changed = (win != oracle[:, None]).sum((2, 3))
    check(not changed[:, 0].any() and not changed[:, 2:].any())
    tables = inventory()
    group = restore()
    prices = {(r["book"], r["mode"]): r for r in records("willow_test_packs")}
    time = {(r["book"], int(r["rep"]), int(r["slot"])): r for r in records("willow_test_times")}
    controls = {
        (r["book"], r["mode"], r["bound"], int(r["level"])): r for r in records("willow_test_audit")
    }
    check(len(prices) == 300 and len(time) == 2160 and len(controls) == 4800)
    seq = order()
    all_rows = []
    parts = []
    for i, m in enumerate(data):
        b = m["book"]
        info = tables[b]
        check(
            (oracle[i] == 0).sum() == int(info["first"]) and oracle[i].sum() == int(info["choices"])
        )
        n = int(info["regions"]) * CELLS
        check(n * (DIM * 2) == int(info["exact"]))
        med, mean = timing(b, seq[i], time, win[i], oracle[i])
        for h, key in enumerate(NAMES):
            base = dict(
                book=b,
                method=key,
                regions=n // CELLS,
                cells=n,
                sites=960,
                ties=int(info["ties"]),
                different=int(changed[i, h]),
                seconds=med[h],
                mean=mean[h],
            )
            if h < 2:
                blank = {k: 0 for k in PUBLIC}
                all_rows.append(
                    dict(
                        **base,
                        **blank,
                        bytes=DIRECT,
                        whole=n * DIM * 2,
                        direct=n * DIM * 2,
                        resident=n * DIM * 2,
                        write=0.0,
                        recover=0.0,
                        uncertain=0,
                        tail_cells=0,
                        table=0,
                        lookup=0,
                    )
                )
                continue
            k, rule = KEYS[h - 2]
            code = group[k]
            j = METHODS.index(k)
            x = prices[b, k]
            d = depth[i, h - 2]
            y = tail[i, j]
            is_cap = rule == "cap"
            check(
                all(
                    int(x[a]) == v
                    for a, v in dict(
                        cells=n,
                        raw=2 * n * DIM,
                        restored=n * DIM,
                        head=n * 528,
                        bounds=n * 16,
                        norm=n * 4,
                        offsets=0 if code.fixed else 4 * n,
                    ).items()
                )
            )
            v = int(x["suffix"])
            check(0 <= int(x["min_tail"]) * n <= v <= int(x["max_tail"]) * n <= n * 14 * 48)
            check(y.min() >= int(x["min_tail"]) and y.max() <= int(x["max_tail"]))
            if code.fixed:
                check((y == 48 * code.fixed).all() and v == n * code.fixed * 48)
            if is_cap:
                check((d <= depth[i, h - 3]).all())
            price = ledger(d, y, is_cap, code.fixed)
            index = sum(int(x[a]) for a in PUBLIC)
            sizes = dict(
                whole=index - (0 if is_cap else int(x["norm"])),
                direct=n * DIM * 2,
                resident=index,
                write=float(x["write"]),
                recover=float(x["read"]),
                table=code.size,
                lookup=code.size + code.means.size * 6,
            )
            stop = d.max(2)
            pending = d == END + 1
            check(((pending.sum(2) == 0) | (pending.sum(2) >= 2)).all())
            check(np.array_equal(np.take_along_axis(d, oracle[i, :, :, None], 2)[:, :, 0], stop))
            all_rows.append(
                dict(
                    **base,
                    **price,
                    **sizes,
                    uncertain=int(pending.any(2).sum()),
                    tail_cells=int(pending.sum()),
                )
            )
            s = i % 30
            for stage in range(START, END + 1):
                old = controls[b, k, rule, stage]
                check(int(old["question"]) == s and int(old["sites"]) == 32)
                check(
                    int(old["seen"]) == (d[s] >= stage).sum()
                    and int(old["remain"]) == (d[s] > stage).sum()
                )
                check(
                    int(old["settled"]) == (stop[s] <= stage).sum() and 0 <= int(old["same"]) <= 32
                )
                entered = d >= stage
                keep = d > stage
                check((entered.sum(2) != 1).all() and (keep.sum(2) != 1).all())
                parts.append(
                    dict(
                        book=b,
                        method=key,
                        stage=stage,
                        cells=int(entered.sum()),
                        settled=int((stop <= stage).sum()),
                        remaining=int(keep.sum()),
                        new=int((stop == stage).sum()),
                        audited=int(old["same"]),
                        squared=float(old["squared"]),
                    )
                )
    return all_rows, parts


def summarize(rows, parts):
    sample = price_draws(SEED, 10000, 60)
    branches = {}

    def vec(k, field):
        a = np.array([r[field] for r in branches[k]])
        check(a.shape == (60,))
        return a

    for k in NAMES:
        branches[k] = [r for r in rows if r["method"] == k]
    cost = {k: sample @ vec(k, "bytes") for k in NAMES}
    elapsed = {k: sample @ vec(k, "seconds") for k in NAMES}
    control = min(
        (k for k in NAMES[:2] if not vec(k, "different").sum()), key=lambda k: elapsed[k][0]
    )
    check(np.all(cost["direct"] == DIRECT * 60))
    summary = []
    changes = []
    stages = []
    for name in NAMES:
        x = branches[name]
        key = x[0]
        check(all((r["table"], r["lookup"]) == (key["table"], key["lookup"]) for r in x))
        counts = {
            k: int(vec(name, k).sum())
            for k in (
                "regions",
                "cells",
                "sites",
                "ties",
                "different",
                *PUBLIC,
                "bytes",
                "direct",
                "whole",
                "resident",
                "uncertain",
                "tail_cells",
            )
        }
        if name not in NAMES[:2]:
            check(counts["bytes"] == sum(counts[k] for k in PUBLIC))
        ratio = band("ratio", div(cost["direct"], cost[name]))
        extra = band("adjusted", div(cost["direct"], cost[name] + key["table"]))
        speed = band("speed", div(elapsed[control], elapsed[name]))
        time_gap = elapsed[name] - elapsed[control]
        byte_gap = cost["direct"] - cost[name] - key["table"]
        switch = div(np.where(byte_gap > 0, byte_gap, np.nan), time_gap) / 1e6
        success = not counts["different"] and ratio["ratio_low"] > 2
        summary.append(
            dict(
                method=name,
                primary=int(name == PICK),
                reference=control,
                **counts,
                dictionary=key["table"],
                lookup=key["lookup"],
                write=vec(name, "write").sum(),
                recover=vec(name, "recover").sum(),
                seconds=vec(name, "seconds").sum(),
                mean=vec(name, "mean").sum(),
                passed=int(success),
                elapsed_passed=int(success and speed["speed_low"] > 2),
                **ratio,
                **extra,
                **speed,
                **band("break_even_MBps", switch),
            )
        )
        for ctrl in NAMES:
            changes.append(
                dict(
                    method=name,
                    control=ctrl,
                    **band("payload", div(cost[ctrl], cost[name])),
                    **band("saved", cost[ctrl] - cost[name]),
                    **band("faster", div(elapsed[ctrl], elapsed[name])),
                )
            )
        if name not in NAMES[:2]:
            total = 60 * 960 * CELLS
            for stage in range(START, END + 1):
                a = [r for r in parts if r["method"] == name and r["stage"] == stage]
                check(len(a) == 60)
                d = {
                    k: sum(r[k] for r in a)
                    for k in ("cells", "settled", "remaining", "new", "audited", "squared")
                }
                check(d["cells"] == total)
                total = d["remaining"]
                stages.append(
                    dict(
                        method=name,
                        stage=stage,
                        **d,
                        checked=60 * 32,
                        rms=np.sqrt(d["squared"] / (60 * 32 * CELLS)),
                    )
                )
            check(
                total == counts["tail_cells"]
                and stages[-1]["settled"] == counts["sites"] - counts["uncertain"]
            )
    return dict(books=rows, summary=summary, paired=changes, levels=stages)


def main(verify):
    if verify:
        check_seals("WILLOW-REPORT")
    for k, data in summarize(*load()).items():
        name = "willow_" + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, data)
        table = records(name)
        check(len(data) == len(table))
        for r, v in zip(data, table, strict=True):
            check(set(r) == set(v))
            for key, x in r.items():
                if x is None:
                    check(v[key] == "")
                elif isinstance(x, (float, np.floating)):
                    check(np.isclose(float(v[key]), x, rtol=1e-10, atol=1e-9))
                else:
                    check(v[key] == str(x))
        print("verified", name, len(data))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
