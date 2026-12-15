"""Live, increasing word budgets for a batch of unknown-title quotation questions."""

import time

import numpy as np

from .collection import Evidence
from .letter_levels import Layout
from .runs import compile_runs
from .wordfield import MODES, prepare

MODES_TEXT = (
    "lexical",
    "exact",
    "path",
    "fraction",
    "member",
    "pooled",
    "fraction_batch",
    "member_batch",
)


def render(library, identifiers):
    """Emit complete, adjacent source sentences in source order. Never cross a title."""
    visible = np.asarray(identifiers)
    if (
        visible.ndim != 2
        or len(visible) == 0
        or not visible.size
        or visible.min() < -1
        or visible.max() >= library.bounds[-1]
    ):
        raise ValueError("Invalid source requests")
    addresses = np.sort(visible, axis=1)
    if ((np.diff(addresses, axis=1) == 0) & (addresses[:, 1:] >= 0)).any():
        raise ValueError("Duplicate source ID")
    row, idx = np.nonzero(addresses >= 0)
    seq = addresses[row, idx]
    book = np.searchsorted(library.bounds[1:], seq, side="right")
    out = [[] for _ in range(len(visible))]
    if not len(seq):
        return out
    cut = (np.diff(row) != 0) | (np.diff(book) != 0) | (np.diff(seq) != 1)
    lo = np.r_[0, np.flatnonzero(cut) + 1]
    hi = np.r_[lo[1:], len(seq)] - 1
    for i, j in zip(lo, hi, strict=True):
        t = book[i]
        name = library.names[t]
        start = int(seq[i] - library.bounds[t])
        stop = int(seq[j] + 1 - library.bounds[t])
        text = " ".join(library.texts[name][start:stop])
        out[row[i]].append(Evidence(name, start, stop, text))
    return out


def lexical(lib, questions, words, limits):
    """Open the highest-scoring source sentences under the same hard caps."""
    loc, score, work = lib.table.select(
        [prepare(*q) for q in questions], 64, MODES.index("lexical")
    )
    ix = np.searchsorted(lib.bounds[1:], loc, side="right")
    center = np.minimum(lib.bounds[ix + 1] - 3, np.maximum(lib.bounds[ix] + 2, loc))
    # Stable preference for the peak, then one and two neighbors.
    items = center[:, :, None] + np.array([0, -1, 1, -2, 2])
    ids = items.reshape(len(loc), -1)
    ids = np.where(np.repeat(loc >= 0, 5, axis=1), ids, -1)
    order = np.argsort(ids, kind="stable", axis=1)
    ordered = np.take_along_axis(ids, order, axis=1)
    duplicate = np.column_stack([np.zeros(len(ids), bool), np.diff(ordered, axis=1) == 0])
    rows, rank = np.nonzero(duplicate)
    ids[rows, order[rows, rank]] = -1
    total = np.where(ids >= 0, words[ids], 0).cumsum(1)
    return [np.where(total <= cap, ids, -1) for cap in limits], work


def open_views(service, requests, mode, limits=(364, 585, 695)):
    if (
        mode not in MODES_TEXT
        or not requests
        or not limits
        or list(limits) != sorted(set(limits))
        or min(limits) <= 0
    ):
        raise ValueError("Expected a nonempty question batch and increasing positive word budgets")
    start = time.perf_counter()
    lib = service.lib
    words = service.cost
    if mode == "lexical":
        ids, work = lexical(lib, requests, words, limits)
        rank = solve = time.perf_counter()
    else:
        a = service.reader.estimate(lib, service.attrs, requests)
        rank = time.perf_counter()
        work = a.work
        if mode == "exact":
            table, _, _, _ = compile_runs(a.centers, lib.bounds, a.posterior, list(limits), words)
            ids = [table[:, k] for k in range(len(limits))]
            solve = time.perf_counter()
        else:
            lay = Layout.from_windows(a.centers, a.posterior)
            if mode in {"path", "pooled"}:
                score, _ = lay.fit(words)
            else:
                score = lay.marginal(words, fraction=mode.startswith("fraction"))
            solve = time.perf_counter()
            pooled = mode.endswith("batch") or mode == "pooled"
            views = (
                lay.pooled(score, limits, words, a.likelihood)
                if pooled
                else lay.single(score, limits, words)
            )
            ids = [lay.matrix(m) for m, _ in views]
    opened = time.perf_counter()
    answer = [render(lib, sequence) for sequence in ids]
    end = time.perf_counter()
    return answer, dict(
        rank=rank - start,
        solve=solve - rank,
        read=opened - solve,
        render=end - opened,
        positions=int(work[:, 1].sum()),
    )
