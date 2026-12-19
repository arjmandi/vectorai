"""A native top-K kernel comparison, with the time to construct lexical impulses kept separate."""

import ctypes
import os
import subprocess
import sys
import time

import numpy as np
from scipy import sparse

from src.data import CACHE, RESULTS, ROOT
from src.literary import Novel

from .common import write
from .relic_data import books, questions

LABELS = ["dense", "events_only", "radius", "adaptive", "fallback"]


def compile_engine():
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    dst = CACHE / ("waves" + ext)
    src = ROOT / "native/waves.cpp"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-ffp-contract=off",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(src),
                "-o",
                str(dst),
            ],
            check=True,
        )
    f = ctypes.CDLL(str(dst)).waves_batch
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    n = ctypes.c_int
    f.argtypes = [n, n, n, i, i, i, d, i, d, i, n]
    f.restype = n
    return f


class Native:
    def __init__(self, n, ptr, sites, impulse, engine=None):
        self.engine = engine if engine else compile_engine()
        if (
            len(ptr) != len(n) + 1
            or len(n) == 0
            or ptr[0] != 0
            or ptr[-1] != len(sites)
            or np.any(np.diff(ptr) < 0)
        ):
            raise ValueError("Invalid pointer arrays")
        for a, b, v in zip(ptr, ptr[1:], n, strict=False):
            if (
                v < 1
                or v > 2**30
                or (
                    a < b
                    and (sites[a] < 0 or sites[b - 1] >= v or (np.diff(sites[a:b]) <= 0).any())
                )
            ):
                raise ValueError("Unsorted or out-of-range events")
        self.n = np.ascontiguousarray(n, "i4")
        self.ptr = np.ascontiguousarray(ptr, "i4")
        self.pos = np.ascontiguousarray(sites, "i4")
        self.v = np.ascontiguousarray(impulse, "d")
        if (
            self.v.shape != (len(sites), 3)
            or not np.isfinite(self.v).all()
            or (self.v < 0).any()
            or len(sites) > 2**30
        ):
            raise ValueError("Invalid impulse data")

    def run(self, method, k, repeat=1):
        ids = np.empty((len(self.n), k), "i4")
        value = np.empty_like(ids, dtype="d")
        calls = np.empty_like(self.n)
        j = LABELS.index(method)
        t0 = time.perf_counter_ns()
        rc = self.engine(
            j, len(ids), k, self.n, self.ptr, self.pos, self.v, ids, value, calls, repeat
        )
        elapsed = time.perf_counter_ns() - t0
        if rc:
            raise ValueError("Invalid native call")
        return ids, value, calls, elapsed / (len(ids) * repeat)


def postings(model, pairs):
    idx = []
    values = []
    ptr = [0]
    for q, r in pairs:
        for i, x in enumerate((q, r)):
            code = model.codes(x, i == 1)
            for col in [3, 4, 5]:
                for j, v in code[col]:
                    idx.append(j)
                    values.append(v * (1.0 if col == 3 else 2.0))
            ptr.append(len(idx))
    matrix = sparse.csr_matrix((values, idx, ptr), shape=(2 * len(pairs), len(model.vocab)))
    directed = matrix @ model.lookup
    a = directed[::2]
    b = directed[1::2]
    # One sparse index holds both values without densifying along sentence coordinates.
    z = (a + b * 1.0j).tocsr()
    z.sort_indices()
    packed = np.column_stack([z.data.real, z.data.imag, z.data.real + z.data.imag])
    return np.full(len(pairs), model.n, "i4"), z.indptr, z.indices, packed


def real():
    q = questions()[:292]
    data = books()
    engine = compile_engine()
    results = []
    order = []
    groups = []
    phase = []
    for title in sorted({v["novel"] for v in q}):
        rows = [i for i, d in enumerate(q) if d["novel"] == title]
        texts = [(q[i]["before"], q[i]["after"]) for i in rows]
        start = time.perf_counter()
        book = Novel(data[title])
        elapsed = time.perf_counter() - start
        times = []
        for _ in range(4):
            t0 = time.perf_counter()
            cfg = postings(book, texts)
            solver = Native(*cfg, engine)
            times.append(time.perf_counter() - t0)
        results.append(cfg)
        order += rows
        groups.extend([title] * len(rows))
        phase.append(
            dict(
                novel=title,
                n=len(rows),
                sentences=book.n,
                write_s=elapsed,
                first_ms=times[0] * 1000 / len(rows),
                warm_ms=np.median(times[1:]) * 1000 / len(rows),
                density=len(cfg[2]) / (book.n * len(rows)),
            )
        )
    write("wave_frontend", phase)
    n = np.concatenate([x[0] for x in results])
    ptr = np.r_[0, np.cumsum(np.concatenate([np.diff(x[1]) for x in results]))]
    x = np.concatenate([row[2] for row in results])
    v = np.concatenate([row[3] for row in results])
    solver = Native(n, ptr, x, v, engine)
    np.savez(CACHE / "waves.npz", n=n, ptr=ptr, x=x, v=v, order=order)
    return solver, np.array(order)


def compare(tag, solver, k, rng, reps=9, rounds=1):
    timings = {m: [] for m in LABELS}
    samples = {}
    for trial in range(1 + reps):
        for method in rng.permutation(LABELS).tolist():
            ids, z, calls, t = solver.run(method, k, rounds)
            if trial:
                timings[method].append(t)
            samples[method] = (ids, z, calls)
    idx, ref, _ = samples["dense"]
    res = []
    for method in LABELS:
        ids, z, calls = samples[method]
        err = np.abs(z - ref)
        bad = (ids != idx).any(1)
        res.append(
            dict(
                panel=tag,
                k=k,
                method=method,
                requests=len(idx),
                n=solver.n.mean(),
                impulses=len(solver.pos) / len(idx),
                density=len(solver.pos) / solver.n.sum(),
                visits=calls.mean(),
                ns=np.median(timings[method]),
                p10=np.quantile(timings[method], 0.10),
                p90=np.quantile(timings[method], 0.90),
                ratio=np.median(timings["dense"]) / np.median(timings[method]),
                different=int(bad.sum()),
                missing=int((ids < 0).any(1).sum()),
                worst=float(err.max()),
                beyond=int((err.max(1) > 1.0e-9 * (1.0 + ref.max(1))).sum()),
                runs=reps,
            )
        )
    print(
        tag,
        k,
        [(z["method"], round(z["ratio"], 2), z["different"], z["beyond"]) for z in res],
        flush=True,
    )
    return res, samples


def study():
    rng = np.random.default_rng(1284)
    solver, order = real()
    records = []
    detail = []
    for k in [1, 8]:
        rows, samples = compare("novels", solver, k, rng, reps=17, rounds=3)
        records.extend(rows)
        inv = np.argsort(order)
        np.savez_compressed(
            RESULTS / f"wave_k{k}.npz", **{m: x[0][inv] for m, x in samples.items()}
        )
        for i in inv:
            a = samples["dense"][0][i]
            for m, (ids, z, calls) in samples.items():
                detail.append(
                    dict(
                        k=k,
                        row=order[i],
                        method=m,
                        nsites=solver.n[i],
                        events=solver.ptr[i + 1] - solver.ptr[i],
                        visits=calls[i],
                        different=int((ids[i] != a).any()),
                        error=np.max(abs(z[i] - samples["dense"][1][i])),
                    )
                )
    write("wave_real", records)
    write("wave_real_detail", detail)


def generate(n, p, size, rng, engine):
    ptr = np.arange(size + 1) * p
    pos = np.concatenate([np.sort(rng.choice(n, p, False)) for i in range(size)])
    impulse = rng.gamma(2.5, size=(size * p, 3))
    impulse[:, :2] *= rng.integers(0, 2, (size * p, 2))
    return Native(np.full(size, n), ptr, pos, impulse, engine)


def scale():
    engine = compile_engine()
    rng = np.random.default_rng(849)
    rows = []
    for n, p, size in [
        (4096, 10, 160),
        (4096, 200, 160),
        (4096, 650, 160),
        (4096, 1000, 160),
        (4096, 1500, 160),
        (4096, 3500, 160),
        (1_000_000, 100, 12),
        (1_000_000, 1000, 12),
        (1_000_000, 10000, 12),
        (1_000_000, 100000, 10),
        (1_000_000, 500000, 2),
        (1_000_000, 1_000_000, 2),
        (10_000_000, 100000, 2),
        (100_000_000, 100000, 1),
    ]:
        obj = generate(n, p, size, rng, engine)
        for k in [1, 8]:
            cmp, _ = compare(f"n{n}_p{p}", obj, k, rng, reps=11 if n <= 1.0e6 else 5)
            rows.extend(cmp)
        write("wave_scale", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "real":
            study()
        elif job == "scale":
            scale()
        else:
            raise ValueError(job)
