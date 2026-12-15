"""Interleaved single-core comparison of scalar event calculations."""

import ctypes
import os
import subprocess
import time

import numpy as np

from src.clock_field import HALF, moment_bounds, moment_events, reference
from src.data import CACHE, ROOT

from .common import write
from .scidata import load


def main():
    cc = os.environ.get("CXX", "/usr/bin/clang++")
    path = CACHE / "event.dylib"
    subprocess.run(
        [
            cc,
            "-O3",
            "-ffp-contract=off",
            "-std=c++17",
            "-dynamiclib",
            str(ROOT / "native/threshold.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(path))
    fp = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int8, ndim=1, flags="C_CONTIGUOUS")
    a, w = np.polynomial.legendre.leggauss(32)
    assert 1 / np.cosh(1.5) ** 2 < 0.18070663892364860
    start = time.perf_counter()
    coeff = moment_bounds().ravel()
    mid = time.perf_counter()
    table = reference(np.linspace(0, 1, 65537), 64)
    table_end = time.perf_counter()
    small = reference(np.arange(66) / 65, 64)
    end = time.perf_counter()
    coeffs = {
        "series": coeff,
        "horner": coeff,
        "lookup": small,
        "table": table,
        "quad": np.r_[w * (HALF / 2), np.tanh(3 * np.exp(-HALF * (a + 1) * 0.5)) ** 2],
    }
    construction = {
        "table": table_end - mid,
        "lookup": end - table_end,
        "series": mid - start,
        "horner": mid - start,
        "quad": None,
    }
    test = load("test")
    rho = np.array([min(1.0, len(t.split()) / 65) for r in test for t in r["sentences"]])
    rng = np.random.default_rng(7634)
    rng.random(40000)
    rng.permutation(rho)
    exact = reference(rho)
    near = exact + rng.uniform(-0.002, 0.002, size=len(rho))
    free = rng.uniform(HALF / 2, HALF, len(rho))
    stress = rng.random(200000)
    tr = reference(stress)
    off = rng.choice([-1.0, 1.0], size=len(stress)) * 10.0 ** rng.uniform(-9, -1, len(stress))
    rows = []
    for panel, r, t, truth in [
        ("ordinary", rho, free, exact),
        ("close", rho, near, exact),
        ("continuous_stress", stress, tr + off, tr),
    ]:
        expected = np.where(t >= truth, 1, -1)
        out = np.empty(len(r), "i1")
        actual, _ = moment_events(r, t, coeff.reshape(2, -1))
        names = [k for k in coeffs if k != "lookup" or panel != "continuous_stress"]
        times = {k: [] for k in names}
        checks = {}
        for repeat in range(32):
            for name in rng.permutation(names).tolist():
                fun = getattr(lib, name)
                fun.argtypes = [ctypes.c_size_t, fp, fp, fp, ip]
                fun.restype = None
                c = coeffs[name]
                tick = time.perf_counter_ns()
                fun(len(r), r, t, c, out)
                elapsed = time.perf_counter_ns() - tick
                if repeat:
                    times[name].append(elapsed / len(r))
                else:
                    if name == "series":
                        assert np.array_equal(actual, out)
                    checks[name] = ((out == 0).sum(), ((out != 0) & (out != expected)).sum())
                    assert checks[name][1] == 0
        for k in names:
            vals = times[k]
            rows.append(
                dict(
                    panel=panel,
                    method=k,
                    n=len(r),
                    bytes=coeffs[k].nbytes,
                    construct_s=construction[k],
                    unresolved=checks[k][0],
                    wrong_decisions=checks[k][1],
                    ns_per_coordinate=np.median(vals),
                    q25=np.quantile(vals, 0.25),
                    q75=np.quantile(vals, 0.75),
                )
            )
    write("field_native", rows)


if __name__ == "__main__":
    main()
