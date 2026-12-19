"""Fixed menus and logged costs. No answer key or grade is read here."""

import sys
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.guten import check
from src.holly_books import HEADS, LEVELS, METHODS, Case
from src.mimosa_forecast import BY_NAME, receipt
from src.mimosa_spans import joint
from src.native import extension
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .acacia_features import commit
from .acacia_inputs import SIZE, books, stem
from .common import write
from .mimosa_choice import check_read
from .mimosa_fit import lock
from .mimosa_forecast import forecasts, options

HOME = CACHE / "holly"


def key(part):
    check(part in SIZE)
    return "holly_" + part + "_"


def path(part, b):
    return HOME / (key(part) + str(b) + ".npz")


def reopen(part, r):
    f = path(part, r["book"])
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        check(z["names"].tolist() == list(METHODS))
        actions = z["actions"]
    check(fingerprint(actions) == r["values"] and actions.shape == (30, len(METHODS), 3))
    return actions


def setup(part):
    lock(part)
    options(part)
    check_seals(
        "HOLLY-PATH-CORE",
        "HOLLY-PATH-CHECK",
        "HOLLY-BOOKS-PLAN",
        "HOLLY-BOOKS-CORE",
        "HOLLY-BOOKS-CODE",
        "MIMOSA-" + part.upper() + "-FORECAST",
        "ACACIA-" + part.upper() + "-INPUTS",
    )
    if part == "test":
        check_seals("HOLLY-BOOKS-VAL-PLACED", "HOLLY-BOOKS-VAL-REPLAY")
    extension("holly_books")
    extension("mimosa")
    HOME.mkdir(exist_ok=True)


def aggregate(rows):
    check(len(rows) == 30 and all(set(t) == set(rows[0]) for t in rows))
    out = {}
    for k in rows[0]:
        if k in ("rule", "step"):
            check(len(set(t[k] for t in rows)) == 1)
            out[k] = rows[0][k]
        elif k.endswith("_sec") or k == "prepare":
            out[k.removesuffix("_sec") + "_seconds"] = sum(t[k] for t in rows)
        elif k == "margin":
            out["ties"] = sum(t[k] == 0 for t in rows)
        else:
            out[k] = sum(t[k] for t in rows)
    if "rounds" in out:
        out["max_rounds"] = max(t["rounds"] for t in rows)
        out["max_purchased"] = max(t["purchased"] for t in rows)
    return out


def commits(part, act, data):
    if act == "verify":
        clock_rows = []
    for name, rows in data.items():
        commit(key(part) + name, rows, act)
        if act == "verify":
            for t in rows:
                for k, v in t.items():
                    if k.endswith("seconds"):
                        clock_rows.append(
                            dict(
                                study=name,
                                book=t["book"],
                                head=t.get("head", "all"),
                                rule=t.get("rule", "all"),
                                step=t.get("step", -1),
                                stage=k,
                                seconds=v,
                            )
                        )
    if act == "verify":
        f = key(part) + "replay"
        write(f, clock_rows)
        check(table(f) == [{k: str(v) for k, v in t.items()} for t in clock_rows])


def run(part, act):
    check(act in ("export", "verify"))
    setup(part)
    if act == "verify":
        check_seals("HOLLY-BOOKS-" + part.upper() + "-PLACED")
    previous = {(int(r["book"]), r["option"]): r for r in table("mimosa_" + part + "_forecast")}
    census = table(stem(part))
    logit = iter(forecasts(part, [BY_NAME[k] for k in HEADS]))
    reader = iter(books(part))
    controls = []
    strategies = []
    measurements = []
    start = clock()
    for j in range(SIZE[part]):
        begin = clock()
        meta, _, _, guard, slots = next(reader)
        b = int(meta["book"])
        loaded = clock()
        bank = {}
        for _ in HEADS:
            p, s, out, h = next(logit)
            check(int(p.id) == b and s.name not in bank)
            bank[s.name] = p, s, out, h
        predicted = clock()
        check(set(bank) == set(HEADS) and len(slots) == 30)
        y = bank[HEADS[0]][0]
        cases = []
        for i, seq in enumerate(slots):
            piece = slice(5 * i, 5 * i + 5)
            pr = y.ptr[5 * i : 5 * i + 6]
            c = Case.make(seq, y.anchor[piece], pr - pr[0])
            r = census[30 * j + i]
            check(
                int(r["book"]) == b and int(r["question"]) == i and len(c.views) == int(r["views"])
            )
            cases.append(c)
        ready = clock()
        actions = []
        audit = 0.0
        for h, name in enumerate(HEADS):
            p, s, out, f = bank[name]
            check(np.array_equal(p.anchor, y.anchor) and np.array_equal(p.ptr, y.ptr))
            x, bias, d = out
            t0 = clock()
            summary, mass = joint(x, y.ptr, bias, d, 5, s.formula)[:2]
            t1 = clock()
            record, detail = receipt(p, s, out, f)
            check_read(previous[b, name], record)
            # Column 5 counts the probability kept in a ranked heap. A normalizer
            # with no heap retains none. The full receipt above checks the ranked run.
            check(
                np.array_equal(summary[:, :5], detail[0][:, :5]) and np.array_equal(mass, detail[1])
            )
            check(
                not summary[:, 5].any()
                and np.array_equal(detail[0][:, 5], np.array([sum(v[:, 4]) for v in detail[2]]))
            )
            audit += clock() - t1
            base = []
            choices = []
            credited = []
            methods = defaultdict(list)
            for i, c in enumerate(cases):
                piece = slice(5 * i, 5 * i + 5)
                pr = y.ptr[5 * i : 5 * i + 6]
                top, rows, v, scores = c.solve(
                    s.formula,
                    x[pr[0] : pr[-1]],
                    pr - pr[0],
                    bias[piece],
                    d,
                    summary[i, 1],
                    mass[piece],
                    30 * j + i + 2 * h + (act == "verify"),
                )
                check(top["possible"] == int(summary[i, 0]) and len(v) == len(LEVELS))
                base.append(top)
                for t in rows:
                    methods[t["rule"], t["step"]].append(t)
                choices.append(v)
                credited.append(scores)
            controls.append(
                dict(
                    book=b,
                    head=name,
                    n=30,
                    logits=record["logits"],
                    probabilities=record["probabilities"],
                    normal_seconds=t1 - t0,
                    scores=fingerprint(*credited),
                    **aggregate(base),
                )
            )
            for items in methods.values():
                strategies.append(dict(book=b, head=name, n=30, **aggregate(items)))
            actions.append(np.stack(choices))
        a = np.concatenate(actions, axis=1)
        file = path(part, b)
        check(file.exists() or act == "export")
        sha = save(file, dict(names=np.asarray(METHODS), actions=a))
        record = dict(
            book=b,
            n=30,
            input=meta["input"],
            methods=len(METHODS),
            views=sum(len(c.views) for c in cases),
            sha=sha,
            values=fingerprint(a),
            bytes=file.stat().st_size,
            load_seconds=loaded - begin,
            predict_seconds=predicted - loaded,
            menu_seconds=ready - predicted,
            receipt_seconds=audit,
            elapsed_seconds=clock() - begin,
        )
        measurements.append(record)
        check(np.array_equal(reopen(part, record), a))
        print(
            part,
            act,
            j + 1,
            b,
            len(strategies),
            round(record["elapsed_seconds"], 3),
            round(clock() - start, 3),
            flush=True,
        )
    check(next(reader, None) is None and next(logit, None) is None)
    commits(part, act, dict(placed=measurements, controls=controls, strategies=strategies))


if __name__ == "__main__":
    run(*sys.argv[1:])
