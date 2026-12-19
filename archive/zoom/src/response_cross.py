"""Isolate compression of either side of the original passage comparison."""

import numpy as np

from .response_audit import (
    SOURCES,
    WRITE,
    check,
    decode,
    lookup_score,
    normalized,
    unrounded,
)
from .response_display import Method, arrange, bundle, mode_layout

FORMATS = ("packed", "means", "center")
ALL = "full"


def pairs():
    yield ALL, ALL, ALL
    for w in SOURCES:
        for a in (*WRITE, ALL):
            for r in (*WRITE, ALL):
                if a != ALL or r != ALL:
                    yield w, a, r


def menu():
    items = [Method(w, a, r, f) for w, a, r in pairs() for f in FORMATS]
    items.extend([Method(ALL, ALL, ALL, k) for k in ("means64", "center64")])
    check(len(items) == len(set(items)) == 101)
    return items


def key(w, m):
    return ALL if m == ALL else w + "_" + m


def budget(spec, positions, tokens, paragraphs):
    """Incremental book assets and work. No encoder, lookup tables, word counts or text."""
    check(spec in menu() and min(positions, tokens, paragraphs) > 0)
    # Half precision K and V per token. Half precision K, b, V per compressed row.
    exact = 2 * 384 * 2 * positions
    small = (32 * 2 + 1) * 12 * 256 * 2
    n = positions if spec.address == ALL else 256
    m = positions if spec.reader == ALL else 256
    width = dict(packed=192, means=1536, center=1536, means64=3072, center64=3072)[spec.format]
    books = exact if spec.reader == ALL else small
    return dict(
        positions=positions,
        tokens=tokens,
        paragraphs=paragraphs,
        write_bytes=(exact if spec.address == ALL else small),
        live_bytes=books,
        passage_bytes=paragraphs * width,
        resident=books + paragraphs * width,
        write_pairs=positions * n * 12,
        read_pairs=tokens * m * 12,
    )


def energy(x):
    check(x.ndim == 2 and x.dtype == np.float64 and len(x) > 1 and np.isfinite(x).all())
    mean = x.mean(axis=0)
    total = np.sum(x * x)
    within = np.sum((x - mean) ** 2)
    common = len(x) * np.dot(mean, mean)
    check(abs(common + within - total) <= 1e-11 * max(1.0, total))
    return dict(total=total, common=common, within=within)


def compare(x, other):
    check(x.shape == other.shape and other.dtype == x.dtype)
    base = energy(x)
    error = energy(other - x)
    return {**base, **{k + "_error": v for k, v in error.items()}}


def direction(p, code, rotation):
    true = normalized(p) @ rotation
    y = normalized(decode(code)).astype("d")
    check(true.shape == y.shape and len(p) > 1)
    return dict(distinct=len(np.unique(code, axis=0)), **compare(true, y))


def rates(x):
    check(x["total"] > 0 and x["within"] > 0)
    return dict(
        common_pct=100 * x["common"] / x["total"],
        relative_pct=100 * np.sqrt(x["total_error"] / x["total"]),
        error_over_spread_pct=100 * np.sqrt(x["total_error"] / x["within"]),
        centered_error_pct=100 * np.sqrt(x["within_error"] / x["within"]),
    )


def score(spec, paragraph, question, packed, rotation):
    x = key(spec.writer, spec.address)
    q = question[key(spec.writer, spec.reader)]
    if spec.format == "packed":
        return lookup_score(q, packed[x], rotation)
    p = paragraph[x]
    if spec.format in ("means", "center"):
        p = p.astype("f").astype("d")
    else:
        check(x == ALL and spec.reader == ALL and spec.format in ("means64", "center64"))
    return unrounded(q, p, spec.format.startswith("center"))


def forecast(paragraph, question, packed, rotation, words):
    pick = menu()
    n = len(question[ALL])
    indices = np.broadcast_to(np.arange(len(words), dtype="i"), (n, len(words))).copy()
    caps = mode_layout(n)
    layouts = {s: [] for s in caps}
    ranks = []
    for spec in pick:
        x = score(spec, paragraph, question, packed, rotation)
        order, show = arrange(x, indices, words, caps)
        ranks.append(order)
        for k, r in show.items():
            layouts[k].append(r)
    return bundle(pick, ranks, layouts)


def verify_shared(new, old):
    """Match the order, every selected ordinal and its first budget and every word charge."""
    check(
        len(new["labels"]) == len(set(new["labels"]))
        and len(old["labels"]) == len(set(old["labels"]))
    )
    stages = [k[:-5] for k in new if k.endswith("_stop")]
    check(set(stages) == {"short", "long"})
    shared = 0
    order_count = budget_count = release_count = 0
    old_ids = {name: i for i, name in enumerate(old["labels"])}
    for j, k in enumerate(new["labels"]):
        if k not in old_ids:
            continue
        i = old_ids[k]
        shared += 1
        check(np.array_equal(new["orders"][j], old["orders"][i]), k)
        order_count += new["orders"][j].size
        for s in stages:
            start, r = new[s + "_stop"][j : j + 2]
            a, b = old[s + "_stop"][i : i + 2]
            check(np.array_equal(new[s + "_release"][start:r], old[s + "_release"][a:b]), k, s)
            check(np.array_equal(new[s + "_cost"][j], old[s + "_cost"][i]), k, s)
            budget_count += new[s + "_cost"][j].size
            release_count += int(r - start)
    return dict(shared=shared, ordinals=order_count, budgets=budget_count, entries=release_count)
