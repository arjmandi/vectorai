"""Independent processes for adversarial and random sequences up to 2**24 words."""

import hashlib
import json
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from src.native import extension

SIZES = (10, 14, 18, 20, 22, 24)
SHAPES = ("constant", "increasing", "cascade", "irregular")


def process_high():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def sample(size, kind):
    if not 1 <= size <= 24:
        raise ValueError("Check sequence size")
    n = 2**size
    if kind == "constant":
        return np.ones((n, 2), "f"), 2.0
    if kind == "increasing":
        return np.arange(-n, n, dtype="f").reshape(-1, 2), 2.0 * n - 10.0
    if kind == "cascade":
        a = np.arange(n - 1, -n - 1, -1, dtype="f").reshape(-1, 2)
        a[-1, -1] = n
        return a, 2.0 * n - 4.0
    if kind == "irregular":
        rng = np.random.default_rng(59110 + size)
        a = rng.integers(-2000, 2001, (n, 2), dtype="i").astype("f")
        a /= 64.0
        return a, 3999.0 / 64.0
    raise ValueError(kind)


def one(size, kind):
    cpp = extension("rates")
    start_ram = process_high()
    x, p = sample(size, kind)
    ptr = np.array([0, len(x)], "i")
    start = perf_counter()
    rates, partners, words, peak, rising = cpp.field(x, ptr)
    built = perf_counter()
    index_ram = process_high()
    full_bytes = rates.nbytes + partners.nbytes + words.nbytes
    del partners, words
    before = perf_counter()
    tree = cpp.Tree(rates, ptr)
    indexed = perf_counter()
    a, b, calls = tree.read(p)
    read = perf_counter()
    tree_ram = process_high()
    del tree
    tick = perf_counter()
    q, z = cpp.direct(x, ptr, p)
    end = perf_counter()
    if not np.array_equal(a, q) or not np.array_equal(b, z) or calls > 2 * len(b) + 1:
        raise ArithmeticError("High fee disagreement")
    return dict(
        shape=kind,
        power=size,
        n=len(x),
        events=x.size,
        price=p,
        peak_depth=peak,
        paired_in_scan=rising,
        paired_at_end=len(x) - rising,
        field_s=built - start,
        tree_s=indexed - before,
        read_s=read - indexed,
        direct_s=end - tick,
        visits=calls,
        returned=len(b),
        input_bytes=x.nbytes,
        all_field_bytes=full_bytes,
        threshold_bytes=rates.nbytes,
        both_workspace_bytes=16 * len(x),
        tree_bytes=16 * x.size + 4,
        initial_rss=start_ram,
        field_rss=index_ram,
        tree_rss=tree_ram,
        overall_rss=process_high(),
        digest=hashlib.sha256(b).hexdigest(),
    )


def many(job):
    from .common import write

    extension("rates")
    results = []
    for size in SIZES if job == "test" else SIZES[:2]:
        for kind in SHAPES:
            outcome = subprocess.check_output(
                [sys.executable, "-m", "experiments.rates_scale", "one", str(size), kind],
                timeout=300,
            )
            row = json.loads(outcome)
            results.append(row)
            print(
                size,
                kind,
                row["peak_depth"],
                round(row["field_s"], 4),
                row["visits"],
                row["overall_rss"],
                flush=True,
            )
            write("rates_" + job + "_scale", results)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        print(json.dumps(one(int(sys.argv[2]), sys.argv[3])))
    elif sys.argv[1] in ("pilot", "test"):
        many(sys.argv[1])
    else:
        raise ValueError("Expected pilot or test")
