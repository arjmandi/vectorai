"""Measure one peak in a fresh process, including input and answer arrays."""

import json
import resource
import sys
import time

import numpy as np

from src.strips import solve
from src.strips_depth import integrate
from src.strips_scale import METHODS, SIZES, make


def memory():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def run(method):
    if method not in METHODS:
        raise ValueError("Invalid memory test")
    short = make("random", 64)

    def get(args):
        if method == "circuit":
            return solve(*args).prices
        return integrate(args, method)[0]

    get(short)
    baseline = memory()
    args = make("random", max(SIZES))
    ready = memory()
    start = time.perf_counter()
    x = get(args)
    elapsed = time.perf_counter() - start
    peak = memory()
    if not np.isfinite(x).all():
        raise ArithmeticError("Missing output")
    print(
        json.dumps(
            dict(
                method=method,
                n=len(x),
                base=baseline,
                inputs=ready,
                peak=peak,
                added=peak - ready,
                seconds=elapsed,
                minimum=x.min(),
                sum=x.sum(),
            )
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
