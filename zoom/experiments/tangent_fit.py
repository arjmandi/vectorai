"""Build the finite reader families, independently by book, head and capacity."""

import argparse
import json
import time
from contextlib import contextmanager

import torch

from src.data import ROOT
from src.edge_data import digest
from src.tangent import Regression, average, constraints, match, response
from src.tangent_choice import RULES, candidates, choose
from src.tangent_data import BOOKS, FOLDER, HEADS, SIZES, calibration, load, original, save
from src.tangent_learn import encode
from src.tangent_remove import best, pursuit, refit, surgeon, survey

from .common import write


class Watch:
    def __init__(self):
        self.items = {}
        self.base = time.perf_counter(), time.process_time()

    @contextmanager
    def step(self, name):
        if name in self.items:
            raise ValueError(f"Duplicated step {name}")
        w, c = time.perf_counter(), time.process_time()
        yield
        self.items[name] = dict(seconds=time.perf_counter() - w, cpu=time.process_time() - c)

    def finish(self):
        w, c = self.base
        return [{**dict(stage=name), **values} for name, values in self.items.items()] + [
            dict(stage="total", seconds=time.perf_counter() - w, cpu=time.process_time() - c)
        ]


def code_id():
    return digest(ROOT / "TANGENTS-CODE.sha256")


def paths(book, h, t):
    stem = FOLDER / f"{book}-{h:02}-{t}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def check(book, h, t):
    path, stat = paths(book, h, t)
    item = json.loads(stat.read_text())
    if (
        item["digest"] != digest(path)
        or item["code"] != code_id()
        or tuple(item[k] for k in ("book", "head", "size")) != (book, h, t)
    ):
        raise ArithmeticError("Unbound or changed coefficients")
    readers = load(path)
    if tuple(readers) != RULES or any(
        m.k.shape != (t, 32) or m.v.shape != (t, 32) or m.size != t * 65 * 4
        for m in readers.values()
    ):
        raise ArithmeticError("Unexpected coefficient shape")
    return item


def write_head(book, h, t):
    path, stat = paths(book, h, t)
    if path.exists() and stat.exists():
        return check(book, h, t)
    watch = Watch()
    info = dict(book=book, head=h, size=t, code=code_id())
    with watch.step("load"):
        src = original(book, h)
        q = calibration(h, True)
        dev = calibration(h, False)
    with watch.step("teacher_fit_selection"):
        data = survey(q, src)
    with watch.step("teacher_validation"):
        truth = response(dev, src, 64)
    rows = []

    def add(group, model, mode, equality=None):
        with watch.step(f"candidates_{group}"):
            rows.extend(candidates(group, model, q, data.target, dev, truth, mode, equality))

    for group in ("am", "kvs", "omp"):
        weights = None
        with watch.step(f"keys_{group}"):
            if group == "am":
                support = best(data.rms, t)
            elif group == "kvs":
                support, fallback = surgeon(data, t)
                info.update(kvs_fallback=int(fallback))
            else:
                support, weights, rejected, restored = pursuit(data, t)
                info.update(omp_rejected=rejected, omp_restored=restored)
        with watch.step(f"refit_{group}"):
            model = refit(src, data, support, weights)
        add(group, model, "standard")
        with watch.step(f"relative_{group}"):
            rel = refit(src, data, support, relative=True)
        add(group + "_rel", rel, "relative")
    with watch.step("principal"):
        compact = average(src, t)
    add("pc", compact, "keys")
    with watch.step("initial"):
        aligned = match(src, compact)
        initial = Regression(q, aligned, data.target).fit(0.001)
        eq = constraints(src, initial)
    add("moment", initial, "keys", eq)
    for field in (False, True):
        group = "field" if field else "direct"
        with watch.step(f"learn_{group}"):
            fits = encode(q, data.target, initial, h, field)
        for it, model in fits.items():
            add(group + str(it), model, "learned" if field else "keys")
    with watch.step("choice"):
        winners = choose(rows)
        if len(rows) != 108:
            raise ArithmeticError(f"Unexpected candidate count {len(rows)}")
    with watch.step("write"):
        save(path, {k: r.memory for k, r in winners.items()})
        info["digest"] = digest(path)
        info["rows"] = [r.row() for r in rows]
        info["winners"] = [dict(rule=label, **row.row()) for label, row in winners.items()]
    info["timing"] = watch.finish()
    tmp = stat.with_suffix(".stage.json")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(stat)
    result = check(book, h, t)
    print(
        "ready",
        book,
        h,
        t,
        len(rows),
        "restored",
        info["omp_restored"],
        "clock",
        round(result["timing"][-1]["seconds"], 3),
        "cpu",
        round(result["timing"][-1]["cpu"], 3),
        flush=True,
    )
    return result


def summarize():
    table = {k: [] for k in ("rows", "winners", "timing", "heads")}
    for t in SIZES:
        for book in BOOKS:
            for h in range(HEADS):
                info = check(book, h, t)
                common = dict(book=book, head=h, size=t)
                for k in ("rows", "winners", "timing"):
                    table[k].extend(dict(**common, **row) for row in info.pop(k))
                table["heads"].append(info)
    for name, rows in table.items():
        write("tangent_" + name, rows)
        print(name, len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["pilot", "all", "check"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task == "pilot":
        for h in (0, 7):
            write_head("alice", h, 128)
        return
    if args.task == "all":
        for t in SIZES:
            for book in BOOKS:
                for h in range(HEADS):
                    write_head(book, h, t)
    summarize()


if __name__ == "__main__":
    main()
