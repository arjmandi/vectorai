"""Read the evidence key only after locking both one- and many-window predictions."""

import hashlib
from pathlib import Path

import numpy as np

from src.data import RESULTS
from src.scroll import address_truth

from .volume_data import gold
from .window_address import CAP, DECISION, METHODS, MODES_OF_USE
from .window_books import MODES, TEST, inputs
from .window_schedule import METHODS as TRACKS
from .window_schedule import saved

FILE = RESULTS / "window_counts.npz"
NAMES = (
    *(f"{m}_{a}" for m in METHODS for a in MODES_OF_USE),
    *(f"match_{m}_{a}" for m in MODES for a in TRACKS),
    "ceiling_nested",
    "ceiling_share",
    "ceiling_all",
    "separate",
    "ceiling_separate",
)
FREE = {
    *(f"{m}_free" for m in METHODS),
    *(f"match_{m}_independent" for m in MODES),
    "ceiling_share",
}


def frozen(file, appendix):
    record = Path("SUBVIEW_WINDOWS_" + appendix + ".sha256")
    sha, path = record.read_text().strip().split()
    if (
        Path(path).resolve() != file.resolve()
        or sha != hashlib.sha256(file.read_bytes()).hexdigest()
    ):
        raise ValueError(f"{file} changed. Lock predictions before using the evidence file.")
    with np.load(file) as a:
        return {k: a[k] for k in a.files}


def contiguous(bounds, rows, alternatives):
    result = np.zeros(rows.shape, np.int32)
    for group in alternatives:
        mask = np.zeros(rows.shape, bool)
        for p in group:
            mask |= (rows <= bounds[p]) & (rows + CAP >= bounds[p + 1])
        result += mask
    return result


def unlinked(bounds, alternatives):
    """Minimum cost of every attainable hit mask for unrelated pieces, in hindsight."""
    items = {}
    for j, group in enumerate(alternatives):
        for p in group:
            items[p] = items.get(p, 0) | (1 << j)
    cost = {0: 0}
    for p, mask in items.items():
        amount = bounds[p + 1] - bounds[p]
        for old, paid in tuple(cost.items()):
            key = old | mask
            cost[key] = min(cost.get(key, int(bounds[-1]) + 1), paid + amount)
    best = [max((s.bit_count(), -paid) for s, paid in cost.items() if paid <= w) for w in CAP]
    return np.array(best, np.int32).T * np.array([[1], [-1]])


def pieces(bounds, candidates, packed, alternatives):
    included = np.unpackbits(packed, axis=1, count=len(candidates)).astype(bool)
    if np.any(included[:-1] & ~included[1:]) or len(set(candidates)) != len(candidates):
        raise ArithmeticError("The chosen quotations do not form a nested set")
    if min(candidates) < 0 or max(candidates) + 1 >= len(bounds):
        raise ValueError("Missing address")
    cost = included @ np.diff(bounds)[candidates]
    hits = np.zeros(len(CAP), np.int32)
    for group in alternatives:
        hits += (included & np.isin(candidates, list(group))).any(1)
    return hits, cost


def measure(book, i, holders, key):
    j = book.id
    ordinal, plans, links, addresses, selection = holders
    t = ordinal[j, i]
    actual = plans["starts"][t].reshape((-1, len(CAP)))
    extra = np.concatenate([selection[links[j, i, m]] for m in MODES])
    if not np.all(extra[:, :, 1] - extra[:, :, 0] == CAP):
        raise ArithmeticError("Unexpected width")
    groups = [key["aligned"][k] for k in key["target"][i]]
    bounds = book.boundaries
    credit = address_truth(bounds, CAP, groups)
    finished = address_truth(bounds, CAP, groups, True)
    if not np.array_equal(finished.credit, finished.best):
        raise ArithmeticError("One complete view may always be expanded")
    views = np.vstack((actual, extra[:, :, 0], credit.start, credit.free, finished.start))
    if np.any(views < 0) or np.any(views + CAP > bounds[-1]):
        raise ArithmeticError("Off the page")
    nested = np.array([m not in FREE for m in NAMES[:-2]])
    positions = views[nested]
    if np.any(np.diff(positions, axis=1) > 0) or np.any(np.diff(positions + CAP, axis=1) < 0):
        raise ArithmeticError("Non-nested display")
    hits = contiguous(bounds, views, groups)
    if np.any(hits > credit.best) or np.any(hits[nested].sum(1) > credit.optimum):
        raise ArithmeticError("Impossible accuracy")
    if not np.array_equal(hits[-3], credit.credit) or not np.array_equal(hits[-2], credit.best):
        raise ArithmeticError("Proof and display differ")
    if not np.array_equal(hits[-1] == len(groups), finished.best):
        raise ArithmeticError("Missed complete schedule")
    choice, cost = pieces(bounds, addresses[t], plans["separate"][t], groups)
    best, price = unlinked(bounds, groups)
    scores = np.vstack((hits, choice, best))
    words = np.vstack((np.broadcast_to(CAP, hits.shape), cost, price))
    if np.any(words > CAP) or np.any(scores > best):
        raise ArithmeticError("Disjoint upper bound failed")
    return dict(
        book=j,
        index=i,
        eligible=bool(all(groups) and j != 37),
        required=len(groups),
        available=sum(bool(r) for r in groups),
        scores=scores.astype(np.int8),
        words=words.astype(np.int16),
        positional=views[-3:],
    )


def run():
    plans = frozen(DECISION, "PLANS")
    ordered = frozen(saved("books"), "books")
    for a, b in (
        (plans["method"], METHODS),
        (plans["mode"], MODES_OF_USE),
        (plans["cap"], CAP),
        (ordered["method"], TRACKS),
        (ordered["limits"], CAP),
    ):
        if not np.array_equal(a, b):
            raise ValueError("Check method order")
    ordinal = {k: i for i, k in enumerate(zip(plans["book"], plans["index"], strict=True))}
    links = {
        k: i
        for i, k in enumerate(zip(ordered["book"], ordered["index"], ordered["mode"], strict=True))
    }
    holders = ordinal, plans, links, plans["ids"], ordered["spans"]
    rows = []
    for j in TEST:
        book = inputs(j)
        answers = gold(j)
        if len(answers["target"]) != len(book.queries):
            raise ValueError("Missing answers")
        rows.extend(measure(book, i, holders, answers) for i in range(len(book.queries)))
    if len(rows) != len(ordinal) or len(rows) != 1953 or sum(r["eligible"] for r in rows) != 1861:
        raise ArithmeticError("Changed evaluation population")
    body = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    body.update(dict(names=NAMES, limits=CAP))
    if FILE.exists():
        with np.load(FILE) as previous:
            if any(not np.array_equal(previous[k], v) for k, v in body.items()):
                raise ArithmeticError("Changed results")
    else:
        np.savez_compressed(FILE, **body)
    print("checked", body["scores"].shape, body["eligible"].sum(), flush=True)


if __name__ == "__main__":
    run()
