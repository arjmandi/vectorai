"""Same-interface measurements for the final evidence decision. All fallbacks are charged."""

import ctypes
import functools
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np

from src.data import CACHE, OUT, RESULTS, ROOT
from src.moments import Weights, decision, jacobi, rule
from src.support import contributions, distribution
from src.support import rule as legendre

from .common import write
from .kernel_eval import panel, score

NAMES = ["jacobi", "adaptive", "unprotected", "coefficients", "marginal", "legendre"]


@functools.cache
def library():
    cc = os.environ.get("CXX", "c++")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"moments.{suffix}"
    flags = ["-dynamiclib"] if suffix == "dylib" else ["-shared", "-fPIC"]
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-ffp-contract=off",
            "-O3",
            *flags,
            str(ROOT / "native/moments.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    mod = ctypes.CDLL(str(path))
    i = ctypes.c_int
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    mod.moments.argtypes = [i, i, i, ints, ints, ints, fp, fp, fp, fp, fp, fp, ints]
    mod.moments.restype = None
    return mod


def enough(d, k, original=False):
    if original:
        x, w = legendre((d + k + 1) // 2, "lower")
        a = 2 * w[:, None] * x[:, None] ** np.arange(k)
    else:
        x, w = jacobi((d + k - 1) // 2)
        a = 2 * w[:, None] * x[:, None] ** (np.arange(k) - 2.0)
    return Weights(x, a, np.ones(k), np.ones(k))


@dataclass
class Batch:
    records: list
    order: int
    stress: bool = False

    def __post_init__(self):
        started = time.perf_counter()
        tables = []
        index = {}
        timing = {k: 0.0 for k in ("fit", "jacobi", "legendre")}

        def table(d, k, kind):
            key = (d, k, kind)
            if key in index:
                return index[key]
            t = time.perf_counter()
            if kind == "fit":
                z = rule(d, k, self.order)
            else:
                z = enough(d, k, kind == "legendre")
            index[key] = len(tables)
            assert np.all(np.isfinite(z.mat))
            tables.extend(
                [
                    len(z.x),
                    *np.c_[z.x, np.pad(z.mat, ((0, 0), (0, 8 - k)))].ravel(),
                    *np.pad(z.floor, (0, 8 - k), constant_values=1.0),
                    *np.pad(z.ceil, (0, 8 - k), constant_values=1.0),
                ]
            )
            timing[kind] += time.perf_counter() - t
            return index[key]

        self.maximum = max(r.count for r in self.records)
        meta, offset, ids, p, mix, zero, norm = [], [0], [], [], [], [], []
        for r in self.records:
            k = min(r.count, 8)
            start = len(mix)
            assert 2 <= r.degree <= r.count and len(r.weights) == len(r.components)
            for w, g in zip(r.weights, r.components, strict=True):
                assert len(g) == 2
                mix.append(w)
                for a, b, z, u in g:
                    assert 0 < len(a) == len(b) and (a >= 0).all() and (a < r.count).all()
                    offset.append(offset[-1] + len(a))
                    ids.append(a)
                    p.append(b)
                    zero.append(z)
                    norm.append(u)
            fit = table(r.degree, k, "fit")
            ref = table(r.degree, k, "jacobi")
            direct = ref if self.stress else table(r.degree, k, "legendre")
            meta.append([r.count, k, start, len(mix), fit, ref, direct])
        assert max(offset[-1], len(tables), self.maximum * 8) < 2**31 - 1
        self.args = (
            len(meta),
            self.maximum,
            np.array(meta, "i4"),
            np.asarray(offset, "i4"),
            np.concatenate(ids).astype("i4"),
            np.concatenate(p).astype("d"),
            np.asarray(mix, "d"),
            np.asarray(norm, "d"),
            np.asarray(zero, "d"),
            np.asarray(tables, "d"),
            np.array(2.0 / (np.arange(self.maximum + 1)[:, None] + np.arange(1, 9)), "d"),
        )
        self.packed_bytes = sum(a.nbytes for a in self.args[2:])
        self.setup = dict(
            pack_s=time.perf_counter() - started - sum(timing.values()),
            packed_bytes=self.packed_bytes,
            **{k + "_s": t for k, t in timing.items()},
        )

    def run(self, name):
        if name == "legendre" and self.stress:
            raise ValueError("No second exact table in scale mode")
        out = np.empty((len(self.records), 12), "i4")
        library().moments(NAMES.index(name), *self.args, out)
        for i in np.flatnonzero(out[:, 11]):
            r = self.records[i]
            k = min(r.count, 8)
            if name == "unprotected":
                tab = rule(r.degree, k, self.order)
                a = tab.apply(r)
                cost = len(tab.x)
            else:
                # The canonical implementation also handles non-nesting and exact ties.
                if r.count > 2048:
                    raise RuntimeError("Large stress case requires blockwise reference")
                a = contributions(r, k)
                cost = (r.degree + k + 1) // 2
            seq, cnt = decision(a)
            out[i, :k] = seq
            out[i, 8] = cnt
            out[i, 9] += cost
        return out


def interleave(b, methods, repeats):
    times = {s: [] for s in methods}
    check = {s: b.run(s) for s in methods}
    for _ in range(repeats):
        for s in RNG.permutation(methods):
            start = time.perf_counter()
            m = b.run(s)
            times[s].append(time.perf_counter() - start)
            assert np.array_equal(check[s], m)
    return check, times


RNG = np.random.default_rng(42)


def evaluate(split, prior, order):
    start = time.perf_counter()
    records, labels, totals = zip(*panel(split, prior), strict=True)
    prepare = time.perf_counter() - start
    b = Batch(records, order)
    ref = np.load(RESULTS / f"support_{split}_{prior}.npz")["nested"].astype(int)
    print(split, prior, len(records), prepare, b.setup, flush=True)
    answers, times = interleave(b, NAMES, 11)
    rows = []
    for s, w in answers.items():
        diff = np.any(w[:, :9] != ref, axis=1)
        if s not in ("unprotected", "marginal"):
            assert not diff.any(), (s, np.flatnonzero(diff)[:15], w[diff][:5], ref[diff][:5])
        f1 = [score(y, t, q, q[8]) for y, t, q in zip(labels, totals, w, strict=True)]
        us = np.asarray(times[s]) * 1e6 / len(w)
        rows.append(
            dict(
                split=split,
                prior=prior,
                method=s,
                n=len(w),
                order=order,
                mean_nodes=w[:, 9].mean(),
                early=w[:, 10].sum(),
                python=w[:, 11].sum(),
                decisions_changed=diff.sum(),
                size_changed=(w[:, 8] != ref[:, 8]).sum(),
                f1=np.mean(f1),
                us=np.median(us),
                q1_us=np.quantile(us, 0.25),
                q3_us=np.quantile(us, 0.75),
                repeats=len(us),
            )
        )
        print(rows[-1], flush=True)
    tag = f"native_{split}_{prior}"
    write(tag, rows)
    write(
        tag + "_trials",
        [
            dict(round=i, **{s: v[i] for s, v in times.items()})
            for i in range(len(times["adaptive"]))
        ],
    )
    write(tag + "_setup", [dict(n=len(records), posterior_s=prepare, **b.setup)])


def long_case(d, seed, hard=False):
    # Many possible addresses and sparse inclusion. Near-ties need a full solve.
    rng = np.random.default_rng(seed)
    q = np.arange(d)
    p = rng.uniform(0.25, 1.75, d) / d
    p[rng.choice(d, 12, replace=False)] = rng.uniform(0.09, 0.73, 12)
    if hard:
        p[0] = 0.975
        p[1] = 0.975 - 1.0e-13
    return distribution(d, [1.0], [((q[: d // 2], p[: d // 2]), (q[d // 2 :], p[d // 2 :]))])


def scale():
    rows = []
    for d, order, cases, reps in [
        (128, 8, 128, 9),
        (512, 12, 32, 7),
        (2048, 16, 6, 5),
        (8192, 22, 1, 3),
        (32768, 28, 1, 2),
        (512, 12, 4, 3),
    ]:
        hard = cases == 4
        records = [long_case(d, 785 + i, hard) for i in range(cases)]
        b = Batch(records, order, stress=True)
        methods = ["jacobi", "adaptive", "unprotected", "marginal", "coefficients"]
        answers, times = interleave(b, methods, reps)
        ref = answers["jacobi"][:, :9]
        for s, w in answers.items():
            diff = (w[:, :9] != ref).any(axis=1)
            if s in ("adaptive", "coefficients"):
                assert not diff.any(), (s, d, w[diff][:5], ref[diff][:5])
            rows.append(
                dict(
                    d=d,
                    order=order,
                    cases=cases,
                    hard=int(hard),
                    method=s,
                    mean_nodes=w[:, 9].mean(),
                    early=w[:, 10].sum(),
                    python=w[:, 11].sum(),
                    decisions_changed=diff.sum(),
                    us=np.median(times[s]) * 1.0e6 / cases,
                    repeats=reps,
                    **b.setup,
                )
            )
        print(
            d,
            hard,
            [
                (x["method"], round(x["us"], 3), x["early"], x["python"])
                for x in rows[-len(methods) :]
            ],
            flush=True,
        )
        write("native_scale", rows)


if __name__ == "__main__":
    library()
    order = json.loads((OUT / "quadrature.json").read_text())["order"]
    for job in sys.argv[1:]:
        if job == "scale":
            scale()
        else:
            evaluate(*job.split("-"), order)
