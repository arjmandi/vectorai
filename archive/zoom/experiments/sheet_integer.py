"""Reproduce the deterministic enclosures for the largest dense example."""

import hashlib
from fractions import Fraction as Q
from time import perf_counter as clock

import numpy as np

from src.claim_integer import BINS, IntegerChain
from src.claim_log import log_increments, price_knots
from src.native import extension

from .common import write
from .sheet_scale import examples

WEIGHTS = (
    "0",
    "0.001",
    "0.0025",
    "0.005",
    "0.01",
    "0.025",
    "0.05",
    "0.075",
    "0.10",
    "0.125",
    "0.15",
    "0.175",
    "0.20",
    "0.225",
    "0.25",
    "0.275",
    "0.30",
    "0.32",
    "0.33",
    "0.33009",
    "0.3300967",
    "0.33009674",
    "0.331",
    "0.34",
    "0.40",
    "0.5",
    "0.75",
    "1",
)


def digest(x):
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def measure():
    extension("claim_integer")
    extension("claim_log")
    n, d = 1048576, 17
    p, q, w, _ = examples(n, d, "dense")
    t = clock()
    x = IntegerChain(p, q)
    build = clock() - t
    rows = []
    for h in (24576, 32768, 65536):
        for a in ("0", "0.001", "0.0025", "0.005", "0.01", "0.10"):
            t = clock()
            z = x.prove(h, a, "0.4")
            charge = clock() - t
            rows.append(
                dict(
                    omissions=h,
                    alpha_min=a,
                    alpha_stop=str(z.stop),
                    proved=int(z.proved),
                    epsilon=str(z.epsilon),
                    closest=float(z.separation),
                    above=float(z.dominance),
                    tail=float(z.tail),
                    first_failure=z.witness,
                    pieces=z.pieces,
                    time=charge,
                )
            )
    write("sheet_enclosures", rows)
    t = clock()
    cert = x.prove(32768, "0.005", "0.40")
    low, high = x.transition(1, cert)
    proof = clock() - t
    if not cert.proved or not Q("0.330096733183480") < low <= high < Q("0.330096733183482"):
        raise ArithmeticError("Certificate changed")
    write(
        "sheet_integer",
        [
            dict(
                n=n,
                d=d,
                rank1=int(x.order[0]),
                rank1_min=int(x.lower[0]),
                rank1_max=int(x.upper[0]),
                weight_den=x.denominator,
                bins=BINS,
                minimum=x.minimum,
                worst=x.worst,
                maximum=x.maximum,
                gap=x.gap,
                cut=cert.hidden,
                omitted_mass=int(x.hidden[cert.hidden]),
                epsilon=str(cert.epsilon),
                low=str(low),
                high=str(high),
                alpha_min=float(low),
                alpha_max=float(high),
                dig_p=digest(p),
                dig_q=digest(q),
                dig_order=digest(x.order.astype("<i4")),
                setup=build,
                check=proof,
            )
        ],
    )
    size = []
    for h in (
        1,
        128,
        367,
        1080,
        3127,
        8192,
        16384,
        24576,
        32768,
        65536,
        n // 8,
        n // 4,
        n // 2,
        n * 3 // 4,
        n - 1,
    ):
        size.append(
            dict(
                displayed=n - h,
                omitted=h,
                scaled_floor=int(x.hidden[h]),
                power=int(x.amount(h)),
                loss=float(x.loss_rate(h, h) * h),
            )
        )
    write("sheet_hard", size)
    needs = []
    for target in ("0.10", "0.25", "0.50", "0.75", "0.90", "0.95", "0.99", "0.999"):
        # e^s > 1+s strictly for s>0. A display omitting h or more falls short.
        goal = Q(target)
        a, b = 0, n
        while b - a > 1:
            h = (a + b) // 2
            if goal * (1 + x.amount(h)) >= 1:
                b = h
            else:
                a = h
        if goal * (1 + x.amount(b)) < 1:
            raise AssertionError("Inconclusive threshold")
        needs.append(
            dict(
                target=target,
                omissions=b,
                scaled_floor=int(x.hidden[b]),
                required=n - b + 1,
                share=(n - b + 1) / n,
            )
        )
    write("sheet_required", needs)
    # This numerical check tests one order. The proof above considers every display.
    t = clock()
    path, _ = log_increments(p, q, w, x.order)
    seconds = clock() - t
    distinct = int(np.count_nonzero(np.diff(path[2]) >= 0))
    bills = np.ones(n, np.int64)
    rows = []
    for key in WEIGHTS:
        a = Q(key)
        t = clock()
        known = a == 0 or a >= cert.start
        lo, hi = x.supports(a, cert) if known else (-1, -1)
        cheap = clock() - t
        t = clock()
        if a in (0, 1):
            logline = path[0 if a else 2]
        else:
            logline = np.logaddexp(np.log(float(a)) + path[0], np.log(float(1 - a)) + path[2])
        ends, _ = price_knots(logline, bills)
        seconds2 = clock() - t
        last = int(ends[-2]) if len(ends) > 1 else 0
        all_steps = int(np.array_equal(ends[:-1], np.arange(1, last + 1)))
        if known and not (lo == hi == last and all_steps):
            raise ArithmeticError(f"Numerical price changes conflict at {key}")
        rows.append(
            dict(
                alpha=key,
                proved=int(known and lo == hi),
                min_views=lo,
                max_views=hi,
                final_share=lo / n if known else np.nan,
                jump=n - lo if known else -1,
                ordered_knots=len(ends),
                last=last,
                all_steps=all_steps,
                rank_mismatch=distinct,
                log_seconds=seconds,
                order_seconds=seconds2,
                certificate_s=cheap,
            )
        )
        print(key, lo, hi, last, all_steps, flush=True)
    write("sheet_weights", rows)


if __name__ == "__main__":
    measure()
