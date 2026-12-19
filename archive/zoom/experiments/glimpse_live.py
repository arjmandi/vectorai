"""Time independent in-process requests and separately isolate the state arithmetic."""

import csv
import gzip
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.glimpse_live import WORK, Service
from src.glimpse_model import evaluate
from src.glimpse_policy import Panel
from src.glimpse_read import SELECTORS, Batch, reader
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glimpse_build import collection, reopen
from .glimpse_fit import FILE, sample
from .glimpse_score import SELECT

ROUNDS = 7


def repeat(methods, rounds, bid, task):
    warm = {name: fn() for name, fn in methods.items()}
    keys = list(methods)
    rng = np.random.default_rng([20959, int(bid), int(task == "service")])
    times = []
    for j in range(rounds):
        for slot, h in enumerate(rng.permutation(len(keys))):
            name = keys[h]
            fn = methods[name]
            a = clock()
            z = fn()
            elapsed = clock() - a
            if task == "service":
                ensure(z == warm[name])
            else:
                ensure(all(np.array_equal(v, w) for v, w in zip(z, warm[name], strict=True)))
            del z
            times.append(
                dict(book=bid, task=task, method=name, round=j, slot=slot, seconds=elapsed)
            )
    return warm, times


def arithmetic(bid, book, prompts, coef, rounds):
    data = Batch.from_text(book.index, prompts)
    items, end = data.full()
    serial = reader(book)
    pairs = reader(book, brute=True)
    ops = {"stream": lambda: serial.batch(items, end), "pairs": lambda: pairs.batch(items, end)}
    warm, times = repeat(ops, rounds, bid, "arithmetic")
    x, visits = warm["stream"]
    y, other = warm["pairs"]
    ensure(np.array_equal(visits, other))
    diff = abs(x - y).max()

    # Full-request fit. The other four scores are not used in this comparison.
    def score(f):
        return evaluate(np.repeat(f, 5, axis=1), "order", coef)[:, 4]

    a, b = score(x), score(y)
    d = np.max(abs(a - b))
    changed = int((a.argmax(1) != b.argmax(1)).sum())
    k = x[:, :, :, 16].astype("i8")
    ensure(k.sum() == visits[:, 0, 1].sum())
    row = dict(
        book=bid,
        queries=len(prompts),
        chapters=book.n,
        postings=visits[:, 0, 2].sum(),
        unique=k.sum(),
        pairs=(k * (k - 1) // 2).sum(),
        feature=diff,
        score=d,
        changed=changed,
    )
    return row, times


def warm_services(book, chosen, params):
    for method in SELECTORS:
        tag = chosen["models"].get(method)
        coef = params[tag] if tag is not None else None
        a = clock()
        s = Service(book, method, coef, **chosen["stops"][method])
        elapsed = clock() - a
        yield (
            method,
            s,
            dict(method=method, index=s.read.bytes(), parameters=s.model.nbytes, create=elapsed),
        )


def decisions(panel, chosen):
    result = {}
    for method in SELECTORS:
        tag = chosen["models"].get(method, method)
        d = panel.by[tag]
        stop = panel.locate(tag, **chosen["stops"][method])
        for task in WORK:
            level = stop if task == "adaptive" else np.full(panel.q, 0 if task == "short" else 4)
            take = np.arange(panel.q), level
            result[method + "_" + task] = dict(slot=level, **{k: v[take] for k, v in d.items()})
    return result


def compare(bid, prompts, idx, expected, warm):
    answers = []
    for name, data in warm.items():
        d = expected[name]
        addr, margin, slot, end, visits = map(np.asarray, zip(*data, strict=True))
        words = np.array([len(p[:b].split()) for p, b in zip(prompts, end, strict=True)])
        ensure(
            np.all([b == len(p) or p[b - 1].isspace() for p, b in zip(prompts, end, strict=True)])
        )
        same = slot == d["slot"][idx]
        delta = abs(margin - d["gap"][idx])
        answers.append(
            dict(
                book=bid,
                method=name,
                queries=len(idx),
                words=words.sum(),
                postings=visits.sum(),
                wrong=int((addr != d["winner"][idx]).sum()),
                level=int((~same).sum()),
                cost=int((words != d["words"][idx]).sum()),
                visits=int((visits != d["postings"][idx]).sum()),
                error=np.max(delta),
            )
        )
    return answers


def run(trial):
    check_seals(
        "GLIMPSE-CHOICE",
        "GLIMPSE-LIVE-PLAN",
        "GLIMPSE-SERVICE",
        "GLIMPSE-TEST-SCORES",
        "GLIMPSE-MODELS",
        "GLIMPSE-TEST-REPORT",
    )
    chosen = json.loads(SELECT.read_bytes())
    with np.load(FILE) as f:
        params = {v: f[v] for v in chosen["models"].values()}
    with gzip.open(RESULTS / "glimpse_test_scores.csv.gz", "rt") as s:
        panel = Panel.load(csv.DictReader(s))
    expected = decisions(panel, chosen)
    rounds = 1 if trial else ROUNDS
    rows = {k: [] for k in ("arithmetic", "times", "checks", "setup")}
    start = clock()
    t = 0
    for j, row in enumerate(collection("test")):
        bid = row["book"]
        a = clock()
        book = reopen(row)
        y = clock() - a
        prompts, right = sample("test", bid, book.n)
        idx = np.array([i for i, (b, _, _) in enumerate(panel.items) if b == bid])
        ensure(np.array_equal(panel.labels[idx], right + 1))
        eq, measure = arithmetic(bid, book, prompts, params[chosen["models"]["order"]], rounds)
        rows["arithmetic"].append(eq)
        rows["times"] += measure
        methods = {}
        for method, s, details in warm_services(book, chosen, params):
            rows["setup"].append(dict(book=bid, bytes=row["bytes"], reopen=y, **details))
            for task in WORK:
                methods[method + "_" + task] = lambda s=s, task=task, prompts=prompts: [
                    s.serve(p, task) for p in prompts
                ]
        warm, times = repeat(methods, rounds, bid, "service")
        rows["times"] += times
        report = compare(bid, prompts, idx, expected, warm)
        rows["checks"] += report
        mismatches = sum(x[k] for x in report for k in ("wrong", "level", "cost", "visits"))
        t += len(idx)
        print(
            bid,
            j + 1,
            t,
            eq["changed"],
            mismatches,
            max(x["error"] for x in report),
            round(clock() - start, 3),
            flush=True,
        )
        if trial:
            print("trial", eq, flush=True)
            return
    ensure(t == 949)
    for k, data in rows.items():
        write("glimpse_live_" + k, data)
    print("verified", t, {k: len(v) for k, v in rows.items()}, flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["trial"]))
    run(bool(sys.argv[1:]))
