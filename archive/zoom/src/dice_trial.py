"""Independent receipt checks and timed, active-row refinement."""

from time import perf_counter

import numpy as np

from .beacon import require
from .dice import CAP, TOTAL, kernel, verify_decision
from .native import extension

CHAINS = ("3:6:exact", "4:exact", "6:exact", "dense:exact")


def subset(w, p, ids):
    lengths = np.diff(p)[ids]
    q = np.r_[0, np.cumsum(lengths)]
    rows = np.arange(q[-1]) + np.repeat(p[ids] - q[:-1], lengths)
    return w[rows], q


def adaptive(w, p, bank, key):
    """Charge a complete new write on the rows inspected again, even if columns overlap."""
    require(key in CHAINS and w.shape[1] == CAP, "Unknown hierarchy")
    result = np.empty((len(p) - 1, 2), dtype=np.int64)
    chosen = np.empty(len(result), dtype=np.int64)
    active = np.arange(len(result))
    requests = 0
    size = 0
    columns = 0
    exact = 0
    for level, name in enumerate(key.split(":")):
        if not len(active):
            break
        a, b = subset(w, p, active) if level else (w, p)
        requests += len(active)
        if name == "exact":
            raw = bank["dense"].project(a, b)
            value = extension("dice").reference(raw, b)
            done = np.ones(len(active), bool)
            exact = len(active)
        else:
            model = bank["dense" if name == "dense" else "adi_" + name]
            raw = model.project(a, b)
            value = model.decode(raw, b)
            done = value[:, 2] == 1
        size += raw.nbytes
        columns += len(active) * raw.shape[1]
        result[active[done]] = value[done, :2]
        chosen[active[done]] = level
        active = active[~done]
        del raw
    require(not len(active) and (chosen >= 0).all(), "Unresolved decision")
    return result, dict(
        attempts=requests, columns=columns, bytes=size, exact=exact, first=int((chosen == 0).sum())
    )


def actions(n):
    k = np.minimum(CAP, n)
    return int(np.sum(k * (2 * n - k + 1) // 2))


def accuracy(table, ref, p):
    verify_decision(table, p)
    certified = table[:, 2] == 1
    same = np.all(table[:, :2] == ref[:, :2], 1)
    require(np.all(~certified | (same & (ref[:, 2] == 1))), "Incorrect certificate")
    return dict(
        correct=int(same.sum()),
        certified=int(certified.sum()),
        mistakes=int((~same & certified).sum()),
    )


def measurement(model, w, p, repeat):
    cold = []
    read = []
    check = None
    for _ in range(repeat):
        t = perf_counter()
        z = model.project(w, p)
        ready = perf_counter()
        record = model.decode(z, p)
        end = perf_counter()
        read.append(end - ready)
        cold.append(ready - t)
        if check is not None:
            require(np.array_equal(check, record), "Changed approximate answer")
        check = record
        size = z.nbytes
        del z
    return check, dict(
        columns=model.width,
        bytes=size,
        seconds=float(np.median(np.add(cold, read))),
        write=float(np.median(cold)),
        scan=float(np.median(read)),
        repeats=repeat,
        low=float(model.ratio[:, 0].min() / (2 * model.scale)),
        high=float(model.ratio[:, 1].max() / (2 * model.scale)),
    )


def full(w, p, repeat=1):
    m = kernel("dense", CAP)
    cold = []
    times = []
    require(w.shape[1] == CAP, "Wrong dimension")
    first = None
    for _ in range(repeat):
        t = perf_counter()
        z = m.project(w, p)
        ready = perf_counter()
        out = extension("dice").reference(z, p)
        end = perf_counter()
        cold.append(ready - t)
        times.append(end - ready)
        if first is not None:
            require(np.array_equal(first, out), "Different full answer")
        first = out
        size = z.nbytes
        del z
    require((out[:, 2] >= 1).all(), "Missing exact answer")
    return out, dict(
        columns=CAP,
        bytes=size,
        seconds=float(np.median(np.add(cold, times))),
        write=float(np.median(cold)),
        scan=float(np.median(times)),
        repeats=repeat,
        low=1.0,
        high=1.0,
    )


def config_row(t, table, ref, w, p):
    return dict(
        strength=t,
        questions=len(ref),
        tokens=len(w),
        actions=actions(np.diff(p)),
        ticket_bytes=w.nbytes,
        stake=TOTAL,
        unique=int((ref[:, 2] == 1).sum()),
        tv_mean=float(table.mean()),
        tv_max=float(table.max()),
    )
