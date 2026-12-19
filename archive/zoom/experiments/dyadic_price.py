"""Verify every binary64 change and benchmark matching address lookups."""

import csv
import gc
import platform
import resource
import sys
from time import perf_counter as clock

import numpy as np

from experiments.anchor_scale import make_law
from experiments.dyadic_run import STYLES, local
from src.claim_anchor import prices
from src.clause_data import RESULTS
from src.dyadic import certify
from src.dyadic_price import checked_price, encode, verify


def all_switches(book):
    # Ordered by increasing price, so the very first address is the broadest.
    k = len(book.keys)
    y, first, multiplicity = np.unique(book.keys, return_counts=True, return_index=True)
    lo, hi = np.nextafter(y, 0.0), np.nextafter(y, np.inf)
    before = k - first
    equal = before - multiplicity
    after = equal.copy()
    if len(hi) > 1:
        after[:-1] -= multiplicity[1:] * (hi[:-1] == y[1:])
    return np.concatenate([lo, y, hi]), np.concatenate([before, equal, after])


def previous(plan):
    logs = plan.log_price[::-1].copy()
    if (logs[1:] < logs[:-1]).any():
        raise ValueError("Unsorted price changes")

    def lookup(xs):
        a = checked_price(xs)
        with np.errstate(divide="ignore"):
            return len(logs) - np.searchsorted(logs, np.log(a), side="right")

    return lookup


def trial(n, style):
    law = make_law(n, style)
    start = clock()
    cert = certify(law.p, law.cost)
    solved = clock() - start
    start = clock()
    book = encode(cert)
    encoded = clock() - start
    start = clock()
    fallback = verify(cert, book)
    checked = clock() - start
    first = prices(law)[0]
    simple = local(law)
    grid = 10.0 ** np.random.default_rng(312).uniform(-80.0, 0.0, 1_000_000)
    boundaries, expected = all_switches(book)
    answers = {"boundary": expected, "grid": book.indices(grid)}
    rank = np.full(len(law.p), len(law.p), dtype=np.int64)
    rank[cert.order] = np.arange(len(cert.order))
    table = []
    for source, xs in [("boundary", boundaries), ("grid", grid)]:
        models = {"prior": first, "local": simple, "rounded": book}
        methods = {"prior": previous(first), "local": previous(simple), "rounded": book.indices}
        output = {k: h(xs) for k, h in methods.items()}
        np.testing.assert_array_equal(output["rounded"], answers[source])
        times = {k: [] for k in methods}
        for rep in range(5):
            for name in list(methods)[:: 1 if rep % 2 == 0 else -1]:
                start = clock()
                ids = methods[name](xs)
                elapsed = clock() - start
                times[name].append(elapsed)
                np.testing.assert_array_equal(ids, output[name])
                del ids
        for key, m in models.items():
            cut = cert.ends[answers[source]]
            t = m.ends[output[key]]
            high = np.r_[-1, np.maximum.accumulate(rank[m.order])]
            wrong = (t != cut) | (high[t] >= t)
            # Contrast vector log implementations with every old scalar call at boundaries.
            # Prebuilt scalar data: its locate implementation would allocate a reversed
            # log view per call. The actual scalar implementation is timed separately.
            mismatch = -1
            single = -1.0
            single_wrong = -1
            if key == "prior" and source == "boundary":
                start = clock()
                scalar = np.fromiter((m.locate(v) for v in xs), np.int64, count=len(xs))
                single = clock() - start
                mismatch = int((scalar != output[key]).sum())
                count = m.ends[scalar]
                single_wrong = int(((count != cut) | (high[count] >= count)).sum())
            table.append(
                dict(
                    n=n,
                    style=style,
                    probes=source,
                    method=key,
                    requests=len(xs),
                    incorrect=int(wrong.sum()),
                    scalar_errors=single_wrong,
                    scalar_discrepancies=mismatch,
                    scalar_seconds=single,
                    median=float(np.median(times[key])),
                    **{f"pass{i}": s for i, s in enumerate(times[key])},
                )
            )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        n=n,
        style=style,
        views=len(book.ends),
        keys=len(book.keys),
        bytes=book.nbytes,
        unique_keys=len(boundaries) // 3,
        exact=book.fallbacks,
        exact_check=fallback,
        solved=solved,
        converted=encoded,
        verify=checked,
        rss_peak=peak if platform.system() == "Darwin" else peak * 1024,
    ), table


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage not in ("pilot", "test"):
        raise ValueError("pilot or test")
    size = 512 if stage == "pilot" else 1048576
    prices(make_law(16, "unit"))
    local(make_law(16, "unit"))
    with (
        (RESULTS / f"dyadic_price_{stage}.csv").open("w", newline="") as a,
        (RESULTS / f"dyadic_probes_{stage}.csv").open("w", newline="") as b,
    ):
        for i, k in enumerate(STYLES):
            gc.collect()
            print(k, "starting", flush=True)
            data, perf = trial(size, k)
            if not i:
                w1, w2 = (
                    csv.DictWriter(a, fieldnames=data.keys()),
                    csv.DictWriter(b, fieldnames=perf[0].keys()),
                )
                w1.writeheader()
                w2.writeheader()
            w1.writerow(data)
            w2.writerows(perf)
            a.flush()
            b.flush()
            print(k, data["views"], data["exact"], perf[0]["incorrect"], flush=True)
