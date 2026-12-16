"""Verify the repeated-name range index against direct scans, including display times."""

import argparse
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.census import solve as old
from src.membership import endpoints, vocabulary
from src.relay import Forecast, solve
from src.tally_choice import LEVELS
from src.vertex_study import verify

from . import pupil_select, tally_select
from .common import write

SEED = 406192
SIZES = (64, 128, 256, 512, 1024, 2048)
MODES = ("old", "screen", "index", "hybrid", "one_screen", "one_hybrid")
READERS = ("teacher", "guard", "posterior")
REPS = (1, 2, 3)
COUNT = (
    "possible",
    "inspected",
    "passed",
    "distinct",
    "repeat",
    "steps",
    "scans",
    "evaluated",
    "avoided",
    "cells",
    "pieces",
    "direct",
    "lookups",
    "groups",
)


def counts(table):
    t = dict(scans=table.work["steps"], evaluated=table.work["distinct"])
    t.update(table.work)
    return {k: t.get(k, 0) for k in COUNT}


def ready():
    for key in ("PLAN", "CHECK", "CODE", "MEASURE"):
        verify(f"RELAY-{key}.sha256")


def warm():
    x = np.arange(128, dtype=float).reshape(-1, 2) / 500 - 0.8
    v = vocabulary(["cc", "dd", "cc", "the", "dd", "cc", "ee", "ee"] * 8)
    old(x, v, 0, True)
    solve(x, v, 0, "all")
    for mode in ("hybrid", "index", "screen"):
        solve(x, v, 0.2, mode)
        solve(x, v, 0.2, mode, Forecast())


def synthetic(n, single):
    if n % 2 or n < 2:
        raise ValueError("Expected an even length")
    rng = np.random.default_rng(SEED + n)
    x = rng.normal(size=(n, 2)) * 0.3
    x[:, 0] -= 5.0
    k = 1 if single else n // 2
    return x, vocabulary([str(i % k) for i in range(n)])


def formula(n, single):
    # A name of length t and first start i finishes its second occurrence
    # at m+i+t-1 (zero based), so the scan visits m+i+t words.
    m = n // 2
    if single:
        return n, n - 1, n * (n - 1)
    repeated = m * (m + 1) // 2
    steps = m * repeated + m * (m + 1) * (2 * m + 1) // 6
    return n * (n + 1) // 2 - repeated, repeated, steps


def equal(original, other, part=False):
    if not np.array_equal(original.logz, other.logz):
        raise ArithmeticError("Partition changed")
    x = original.conditional
    if part:

        def key(t):
            u, v = t.spans.astype(np.int64).T
            return (u << 32) + v

        a, b = key(original), key(other)
        index = np.searchsorted(a, b)
        if np.any(index >= len(a)) or not np.array_equal(a[index], b):
            raise ArithmeticError("Lost a canonical address")
        x = x[index]
    elif not np.array_equal(original.spans, other.spans):
        raise ArithmeticError("Addresses changed")
    err = float(np.abs(x - other.conditional).max(initial=0.0))
    if not err <= 2e-9:
        raise ArithmeticError(f"Conditional probability changed by {err}")
    return err


def all_names(n, single, rng):
    x, v = synthetic(n, single)
    expected = formula(n, single)
    modes = ["all", "old"] if n <= 512 else ["all"]
    results = []
    for rep in REPS:
        tables = {}
        for rank, method in enumerate(rng.permutation(modes).tolist(), 1):
            t = perf_counter()
            q = old(x, v, 0, True) if method == "old" else solve(x, v, 0, "all")
            took = perf_counter() - t
            tables[method] = q
            c = counts(q)
            if (len(q.spans), c["repeat"], c["steps"]) != expected:
                raise ArithmeticError("Direct work identity failed")
            if method == "all" and (
                c["pieces"] > 4 * c["possible"] or c["groups"] != c["possible"] or c["scans"] != 0
            ):
                raise ArithmeticError("Unexpected event count")
            if not np.all((q.conditional >= 0) & (q.conditional <= 1)):
                raise ArithmeticError("Probability outside range")
            results.append(
                dict(
                    words=n,
                    kind="same" if single else "twice",
                    rep=rep,
                    rank=rank,
                    method=method,
                    seconds=took,
                    names=len(q.spans),
                    payload=q.spans.nbytes + q.conditional.nbytes + q.logz.nbytes,
                    **c,
                    checked=0,
                    error="",
                    changes="",
                )
            )
            del q
        if "old" in tables:
            delta = equal(tables["old"], tables["all"])
            for row in results[-2:]:
                row.update(checked=4 * len(tables["old"].spans), error=delta, changes=0)
        del tables
    return results


def dense():
    rng = np.random.default_rng(SEED)
    output = []
    for single in (False, True):
        for n in SIZES:
            rows = all_names(n, single, rng)
            print(
                "same" if single else "twice",
                n,
                len(rows),
                round(sum(r["seconds"] for r in rows), 3),
                flush=True,
            )
            output += rows
    write("relay_dense", output)


@dataclass(frozen=True)
class Case:
    source: object
    scores: np.ndarray
    tokens: tuple
    head: np.ndarray


def examples(data, kind):
    if kind == "teacher":
        d = tally_select.frozen()["count12"]
        raw = tally_select.read(data, "valid", 4)
    elif kind in READERS:
        d = pupil_select.frozen(kind)["count12"]
        raw = pupil_select.read(data, "valid", kind)
    else:
        raise ValueError("Unknown observation set")
    if d.depth != 12 or d.path:
        raise ArithmeticError("Check settings")
    items = [
        Case(r.x, endpoints(scores[-1], d.temperature, d.fee), vocabulary(r.x.words), h[-1])
        for r, (scores, h) in zip(data, raw, strict=True)
    ]
    return items, d


def decide(item, d, mode):
    x, v = item.scores, item.tokens
    price = round(d.price - 0.125, 3)
    if mode == "old":
        q = old(x, v, price)
        prior = q.mixture(item.head, d.trust, d.head, d.null)
    elif mode.startswith("one_"):
        head = Forecast(item.head, d.trust, d.head, d.null)
        q = solve(x, v, price, mode[4:], head)
        prior = q.prior
    else:
        q = solve(x, v, price, mode)
        prior = q.mixture(item.head, d.trust, d.head, d.null)
    shown = d.read(item.source, q, prior)
    return q, tuple(shown[k] for k in LEVELS)


def run_pass(items, d, method):
    t = perf_counter()
    answer = [decide(x, d, method) for x in items]
    return answer, perf_counter() - t


def compare(gold, result, method):
    checked = changes = names = shown = 0
    delta = 0.0
    work = dict.fromkeys(COUNT, 0)
    fixed = method.startswith("one_")
    for (a, y), (b, z) in zip(gold, result, strict=True):
        delta = max(delta, equal(a, b, fixed))
        checked += b.conditional.size
        changes += sum(j != k for j, k in zip(y, z, strict=True))
        shown += sum(map(len, z))
        names += len(b.spans)
        for k, v in counts(b).items():
            work[k] += v
    return dict(
        names=names,
        **work,
        checked=checked,
        error=delta,
        changes=changes,
        views=3 * len(gold),
        shown=shown,
    )


def selective():
    rng = np.random.default_rng(SEED + 1)
    data = tally_select.data_for("valid")
    output = []
    for kind in READERS:
        samples, d = examples(data, kind)
        reference, ref = run_pass(samples, d, "old")
        print(kind, "reference", round(ref, 3), flush=True)
        for rep in REPS:
            for rank, method in enumerate(rng.permutation(MODES).tolist(), 1):
                result, seconds = run_pass(samples, d, method)
                row = compare(reference, result, method)
                del result
                output.append(
                    dict(
                        reader=kind,
                        method=method,
                        rep=rep,
                        rank=rank,
                        n=len(samples),
                        seconds=seconds,
                        **row,
                    )
                )
                print(
                    kind, rep, method, round(seconds, 3), row["changes"], row["error"], flush=True
                )
        del samples, reference
    write("relay_select", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["dense", "selective"])
    job = parser.parse_args().task
    ready()
    warm()
    (dense if job == "dense" else selective)()
