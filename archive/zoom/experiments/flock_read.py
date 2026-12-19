"""Publish identities and parity checks before applying the marks."""

from time import perf_counter

import numpy as np

from src.edge_data import digest
from src.flock import POWERS, accuracy, record
from src.flock_input import DIR
from src.flock_view import HISTORY, HYBRID, METHODS, MIX, chosen, display
from src.reciprocal_view import PRICES, WIDTHS
from src.vertex_study import verify

from .common import write
from .flock_select import reader
from .rooted_data import tab


def check_pars():
    verify("FLOCK-SELECT.sha256")
    rate, price = {}, {}
    for a in tab("flock_choice"):
        k = a["method"]
        rate[k] = float(a["parameter"])
        price[k] = float(a["price"])
        valid = (
            POWERS
            if k in HISTORY
            else MIX
            if k in HYBRID
            else {"single": (0,), "exclude": (1,), "matched": POWERS, "average": (0.5,)}[k]
        )
        if rate[k] not in valid or price[k] not in PRICES:
            raise ValueError("Check settings")
    if tuple(rate) != METHODS or rate["matched"] != rate["online"]:
        raise ArithmeticError("Unmatched operating point")
    return rate, price


def destination(b):
    return DIR / f"reading-{b}.npz"


def audit(t, pars, b, current):
    p = t["probability"]
    f = t["count"]
    r = pars["online"]
    last = p.shape[0] // 2
    earlier = record(p[:last], f[:last], [r])[0, 0]
    if not np.array_equal(earlier, current["online"][:last]):
        raise ArithmeticError("Lookahead")
    later = record(p[::-1], f[::-1], [r], True)[0, 0, ::-1]
    err = np.max(abs(later - current["matched"]))
    if err > 1e-10:
        raise ArithmeticError("Different batch posterior")
    n, m = p.shape
    stats = []
    for i, rank in enumerate((0, 1, 7, 31)):
        j = np.argsort(-p.max(0))[rank]
        stats.append(
            dict(
                book=b,
                position=i,
                high=p[:, j].max(),
                **accuracy(f, p[:, j], int(p[:, j].argmax())),
            )
        )
    return dict(
        n=n,
        locations=m,
        causal=earlier.size,
        reverse=later.size,
        err=err,
        cells=n * m,
        bytes=16 * 8 * m,
        reads=n * 64,
    ), stats


def validate(z, words):
    for k in METHODS:
        r, s, e = (z[k + "_" + tag] for tag in ("rank", "zoom", "levels"))
        if (
            r.shape != (len(s), 512)
            or s.shape != (len(r), WIDTHS[-1] // 30)
            or e.shape != (len(s), 4)
            or np.any((r < 0) | (r >= len(words)))
            or np.any((s < -1) | (s >= len(words)))
            or np.any(np.diff(e, axis=1) < 0)
            or not np.array_equal((s >= 0).sum(1), e[:, -1])
            or np.any(words[r] < 30)
            or np.any((s >= 0) & (words[s] < 30))
            or np.any(np.diff(np.sort(r, axis=1), axis=1) == 0)
        ):
            raise ValueError("Inconsistent display")
        for a, b in zip(s, e, strict=True):
            if (
                np.any(a[: b[-1]] < 0)
                or len(np.unique(a[: b[-1]])) != b[-1]
                or any(words[a[:v]].sum() > cap for v, cap in zip(b, WIDTHS, strict=True))
            ):
                raise ValueError("Invalid address menu")


def main():
    rate, price = check_pars()
    rows = []
    precision = []
    for b, x, t in reader("test"):
        start = perf_counter()
        words = np.array([len(p.split()) for p in x.docs])
        current = chosen(t, rate)
        fitted = perf_counter()
        z = {}
        for name, v in current.items():
            r, s, e = display(t, v, words, price[name])
            z[name + "_rank"] = r
            z[name + "_zoom"] = s
            z[name + "_levels"] = e
        elapsed = perf_counter()
        validate(z, words)
        checks, stats = audit(t, rate, b, current)
        precision.extend(stats)
        np.savez(destination(b), **z)
        rows.append(
            dict(
                book=b,
                **checks,
                seconds_fit=fitted - start,
                seconds_pages=elapsed - fitted,
                sha256=digest(destination(b)),
            )
        )
        print(b, len(x.qs), checks["err"], elapsed - start, flush=True)
    for i, v in enumerate((1.0 - 1e-3, 1.0 - 1e-5, 1.0 - 1e-7)):
        precision.append(
            dict(
                book=-1,
                position=i,
                high=v,
                **accuracy(np.full((2, 4), 0.25), np.array([v, 1.0e-7]), 0),
            )
        )
    write("flock_display", rows)
    write("flock_precision", precision)


if __name__ == "__main__":
    main()
