"""Time, simultaneous intervals and evidence for the fresh-string service."""

from collections import defaultdict

import numpy as np

from .stream_read import ARMS, MODES, SEARCH


def rows_for(timing, counts):
    cells = defaultdict(list)
    identities = set()
    for r in timing:
        key = r["book"], r["trial"], r["index"], r["input"], r["method"]
        if (
            key in identities
            or r["book"] not in counts
            or r["trial"] not in (0, 1)
            or not 0 <= r["index"] < counts[r["book"]]
            or key[-2:] not in ARMS
            or min(r["seconds"], r["search"]) <= 0
            or abs(sum(r[x] for x in ("encode", "form", "search")) - r["seconds"]) > 1e-10
        ):
            raise ValueError("Check complete, paired clocks and stage costs")
        identities.add(key)
        for k in (r["book"], "all"):
            cells[k, r["input"], r["method"]].append(r)
    if len(identities) != sum(counts.values()) * len(ARMS) * 2:
        raise ValueError("Missing timing")
    return cells


def summary(cells):
    result = []
    for (book, u, v), items in cells.items():
        s = np.asarray([r["seconds"] for r in items])
        total = {
            k: sum(r[k] for r in items)
            for k in (
                "seconds",
                "encode",
                "form",
                "search",
                "opened",
                "count",
                "score_set",
                "score_order",
            )
        }
        result.append(
            dict(
                book=book,
                input=u,
                method=v,
                observations=len(items),
                **total,
                median=np.median(s),
                p95=np.quantile(s, 0.95),
                fraction=total["opened"] / total["count"],
                select_share=total["search"] / total["seconds"],
                at_zero=total["seconds"] / (total["encode"] + total["form"])
                if total["encode"] + total["form"] > 0
                else np.nan,
            )
        )
    return result


def compare(rows, books, n=20000):
    if n < 1 or len(books) != len(set(books)) or not books:
        raise ValueError("Check panel")
    table = {(r["book"], r["input"], r["method"]): r for r in rows}
    idx = np.random.default_rng(128704).integers(len(books), size=(n, len(books)))
    weights = np.bincount(
        (idx + np.arange(n)[:, None] * len(books)).ravel(), minlength=n * len(books)
    ).reshape(n, len(books))
    tail = 0.025 / 8
    results = []
    for mode in MODES:
        for quantity in ("search", "seconds"):

            def values(name, mode=mode, quantity=quantity):
                return np.array([table[b, mode, name][quantity] for b in books])

            baseline = values(SEARCH[0])
            for method in SEARCH[1:]:
                change = values(method)
                ratios = (weights @ baseline) / (weights @ change)
                lower, upper = np.quantile(ratios, [tail, 1 - tail])
                results.append(
                    dict(
                        input=mode,
                        clock=quantity,
                        direct=SEARCH[0],
                        method=method,
                        total=change.sum(),
                        reference=baseline.sum(),
                        ratio=baseline.sum() / change.sum(),
                        lower=lower,
                        upper=upper,
                        books=len(books),
                        draws=n,
                    )
                )
    return results


def response(meta, ids):
    if (
        ids.shape != (meta.n, 8)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(meta.lengths)
    ):
        raise ValueError("Check paragraph indices")
    if np.any(np.diff(np.sort(ids.astype(int), axis=1), axis=1) <= 0):
        raise ValueError("Repeated paragraph")
    hits = np.zeros((len(meta.pairs), 2), bool)
    rows = meta.rows[meta.evid]
    for j, k in enumerate((3, 8)):
        np.logical_or.at(hits[:, j], meta.evid, (ids[rows, :k] == meta.addr[:, None]).any(axis=1))
    have = np.zeros((meta.n, 2), int)
    np.add.at(have, meta.rows, hits)
    return np.column_stack(
        (
            have[:, 0] > 0,
            have[:, 1] == meta.needed,
            have[:, 1] / meta.needed,
            meta.lengths[ids].sum(axis=1),
        )
    )
