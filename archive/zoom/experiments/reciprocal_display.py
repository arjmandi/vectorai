"""Freeze the test addresses for every reader without consulting the test evidence labels."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from src.data import CACHE
from src.edge_data import digest
from src.reciprocal_data import DIR
from src.reciprocal_view import (
    BASE,
    COUNTS,
    COUPLED,
    MATCHED,
    PRICES,
    STRENGTH,
    WIDTHS,
    Predictions,
    Reading,
)
from src.vertex_study import verify

from .common import write
from .reciprocal_select import panel
from .rooted_data import files, tab

NAMES = (*BASE, *COUPLED, MATCHED, "paid")


def settings():
    verify("RECIPROCAL-SELECTED.sha256")
    verify("INFLUENCE-CHOICES.sha256")
    prices, strengths = {}, {}
    for r in tab("reciprocal_selected"):
        k = r["method"]
        prices[k] = float(r["price"])
        v = float(r["strength"])
        if k not in BASE:
            strengths[k] = v
    (r,) = [
        v for v in tab("influence_selected") if v["method"] == "local" and int(v["depth"]) == 64
    ]
    prices["paid"] = float(r["price"])
    if (
        set(prices) != set(NAMES)
        or set(strengths) != set((*COUPLED, MATCHED))
        or strengths[MATCHED] != strengths["gradient"]
        or not set(prices.values()) <= set(PRICES)
        or not set(strengths.values()) <= set(STRENGTH)
        or prices["paid"] != 0.75
    ):
        raise ValueError("Check operating settings")
    return strengths, prices


def paid(x, proof):
    verify("INFLUENCE-ORDERS.sha256")
    (r,) = [t for t in tab("influence_decisions") if int(t["book"]) == x.book]
    f = CACHE / "roles" / f"communication-final-{x.book}.npz"
    raw = proof[1]
    if digest(f) != r["sha256"] or digest(raw) != proof[2]:
        raise ArithmeticError("Changed paid control")
    with np.load(f) as t, np.load(raw) as z:
        ids = z["ids"]
        if not np.array_equal(t["plain_0"], z["faces_relative"]):
            raise ArithmeticError("Mismatch with reference scoring")
        order = np.lexsort((ids, -t["plain_0"]), axis=1)
        if not np.array_equal(np.take_along_axis(ids, order, axis=1), x.ids):
            raise ArithmeticError("Different nominated sets")
        return np.take_along_axis(t["local_64"], order, axis=1).astype(float)


def saved(b):
    return DIR / f"pages-{b}.npz"


def create(n):
    return {
        f"{k}_{label}": np.full((n, size), -1, "i")
        for k in NAMES
        for label, size in (
            ("rank", max(COUNTS)),
            ("zoom", 512),
            ("levels", len(WIDTHS)),
            ("single", 32),
        )
    }


def view(t, name, mode, size):
    prefix = name + "_"
    if mode == "single" and size == 1024:
        return t[prefix + "single"]
    if mode == "rank" and size in COUNTS:
        return t[prefix + "rank"][:, :size]
    if mode == "zoom" and size in WIDTHS:
        z = t[prefix + "zoom"]
        n = t[prefix + "levels"][:, WIDTHS.index(size)]
        return np.where(np.arange(z.shape[1]) < n[:, None], z, -1)
    raise ValueError("Unknown display format")


def check(t, words):
    n = len(t["direct_rank"])
    if set(t) != set(create(1)):
        raise ArithmeticError("Missing address selection")
    for k in NAMES:
        size = t[k + "_levels"]
        for label, width in (("rank", 512), ("zoom", 512), ("single", 32)):
            x = t[k + "_" + label]
            if x.shape != (n, width) or np.any((x < -1) | (x >= len(words))):
                raise ValueError("Invalid address")
            present = x >= 0
            if np.any(np.diff(present.astype(int), axis=1) > 0):
                raise ValueError("Missing address before later selection")
            w = np.sort(x, axis=1)
            if np.any((np.diff(w, axis=1) == 0) & (w[:, :-1] >= 0)):
                raise ArithmeticError("Repeated paragraph")
            if label == "zoom":
                if (
                    size.shape != (n, len(WIDTHS))
                    or np.any(np.diff(size, axis=1) < 0)
                    or not np.array_equal(size[:, -1], present.sum(1))
                ):
                    raise ArithmeticError("Lost previous evidence")
                cost = (words[x] * present).cumsum(1)
                costs = np.take_along_axis(np.column_stack((np.zeros(n), cost)), size, axis=1)
                if (size < 0).any() or np.any(costs > np.asarray(WIDTHS)):
                    raise ArithmeticError("Exceeded word budget")
            if label == "single" and ((words[x] * present).sum(1) > 1024).any():
                raise ArithmeticError("Exceeded single view budget")
            if label == "rank":
                if (
                    (present.sum(1) < 64).any()
                    or k not in ("shortlist", "filtered")
                    and not present.all()
                ):
                    raise ArithmeticError("Insufficient proposals")


def display(x, observed, strengths, prices, proof):
    start = perf_counter()
    fixed = paid(x, proof)
    words = np.array([len(p.split()) for p in x.docs], "i")
    n = len(x.qs)
    t = create(n)
    audit = defaultdict(list)
    for i in range(n):
        predictions = Predictions(x, i, observed)
        out, report = predictions.solve(strengths)
        out["paid"] = Reading(x.ids[i], fixed[i])
        for r in report:
            audit[r["equation"], r["strength"]].append(r)
        for k, v in out.items():
            idx = v.rank(max(COUNTS))
            t[k + "_rank"][i, : len(idx)] = idx
            selected, steps = v.menu(words, prices[k])
            t[k + "_zoom"][i, : len(selected)] = selected
            t[k + "_levels"][i] = steps
            single, _ = v.menu(words, prices[k], True)
            t[k + "_single"][i, : len(single)] = single
    check(t, words)
    elapsed = perf_counter() - start
    path = saved(x.book)
    alt = path.with_suffix(".stage.npz")
    np.savez_compressed(alt, **t)
    alt.replace(path)
    with np.load(path) as a:
        if not all(np.array_equal(a[k], v) for k, v in t.items()):
            raise ArithmeticError("Mismatched display archive")
    rows = []
    for (name, s), proofs in audit.items():
        fields = {
            k: max(w[k] for w in proofs)
            for k in ("residual", "first_error", "displacement", "mass")
        }
        rows.append(dict(book=x.book, n=n, equation=name, strength=s, **fields))
    return dict(
        book=x.book,
        n=n,
        methods=len(out),
        menus=n * len(out),
        seconds=elapsed,
        bytes=path.stat().st_size,
        sha256=digest(path),
    ), rows


def main():
    verify("RECIPROCAL-DISPLAY-CODE.sha256")
    strengths, prices = settings()
    sources = files("test")
    output = []
    logs = []
    for x, observed in panel("test"):
        row, numerics = display(x, observed, strengths, prices, sources[x.book])
        output.append(row)
        logs += numerics
        print("display", x.book, row["n"], round(row["seconds"], 3), flush=True)
    write("reciprocal_display", output)
    write("reciprocal_precision", logs)


if __name__ == "__main__":
    main()
