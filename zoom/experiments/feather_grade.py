"""Verify the sealed prediction tables before computing answer metrics or article intervals."""

import sys
from collections import defaultdict

import numpy as np

from src.beacon import RULES, locate, require
from src.beacon_record import PANELS as ORIGINAL
from src.data import squad
from src.feather_grade import SETS, Quote, article_rows, summarize
from src.pointer import votes
from src.velocity_store import check_seals

from .common import score, write
from .observation_log import archive
from .reader_replay import compare, load, records


def replay():
    check_seals("FEATHER-QUOTE-PLAN", "FEATHER-TEST", "FEATHER-RESULTS")
    results, paired = summarize(load("feather"), SETS)
    compare(records("feather_answers"), results)
    compare(records("feather_differences"), paired)
    print("verified", len(results), len(paired), flush=True)


def audit(panel, receipt):
    from .feather_quotes import (
        CONTROL,
        HOME,
        MODES,
        PANELS,
        SWAP,
        file_digest,
        locate_archive,
        valid,
    )

    file = HOME / f"{panel}-unpaid.npz"
    require(
        receipt["panel"] == panel
        and int(receipt["n"]) == PANELS[panel]
        and file.stat().st_size == int(receipt["size"])
        and file_digest(file) == receipt["sha"],
        "Unknown forecast",
    )
    with np.load(file) as s:
        vectors = dict(s)
    require(
        set(vectors) == {"main", "opening", "rows", "ids", *CONTROL, *MODES, *SWAP},
        "Incomplete forecast",
    )
    y, rows, ids, ptr, slots = locate_archive(panel)
    opening = locate(y)
    require(
        np.array_equal(vectors.pop("opening"), opening)
        and np.array_equal(vectors.pop("ids"), ids)
        and np.array_equal(vectors.pop("rows"), rows)
        and np.array_equal(vectors["main"], y["head"]),
        "Prediction order changed",
    )
    t = np.arange(len(rows))
    for k, v in vectors.items():
        fixed = k in SWAP or (panel in ORIGINAL and k in CONTROL)
        valid(v, y["lengths"][t, opening] if fixed else y["lengths"])
    return y, rows, ids, ptr, slots, vectors


def points(ids, ptr, slots, head, rank):
    ii = np.arange(len(ids))
    locations = head if head.ndim == 2 else head[ii, rank]
    base = ptr[ids[ii, rank]]
    a = base + locations[:, 0].astype(int)
    b = base + locations[:, 1].astype(int) - 1
    return np.column_stack((rank, slots[a, 0], slots[b, 1])).astype("i8")


def evaluate(data, rows, ids, coords):
    # All labels are opened downstream from the full acquisition audit.
    result = np.empty((len(rows), 4))
    for i, (j, start, end) in enumerate(coords):
        pos = rows[i]
        address = ids[i, j]
        text = data.docs[address]
        require(
            0 <= start < end <= len(text) and bool(text[start:end].strip()), "Missing quotation"
        )
        em, f1 = score(text[start:end], data.refs[pos])
        source = int(address == data.labels[pos])
        result[i] = em, f1, source, f1 * source
    return Quote(coords, result)


def examples(panel, receipt, data):
    y, rows, ids, ptr, slots, heads = audit(panel, receipt)
    opening = locate(y)
    n = len(rows)
    all_rows = np.ones(n, bool)
    group = data.cluster[rows]
    truth = ids == data.labels[rows, None]
    correct = truth.argmax(1)
    require(np.all(truth.sum(1) <= 1), "Multiple source addresses")
    table = {}
    for role, keep in (("opening", all_rows), ("correct", truth.any(1)), ("joint", all_rows)):
        quotes = {}
        for name, head in heads.items():
            if role != "opening" and head.ndim != 3:
                continue
            if role == "joint":
                rank = votes(y["prior"], head, **RULES)[0]
                if name == "main":
                    require(np.array_equal(rank, opening), "Original voting rule has changed")
            else:
                rank = opening if role == "opening" else correct
            coords = points(ids, ptr, slots, head, rank)
            if role == "opening" and name == "main":
                i = np.arange(n)
                require(
                    np.array_equal(coords[:, 1], y["starts"][i, rank])
                    and np.array_equal(coords[:, 2], y["ends"][i, rank]),
                    "Different baseline quotation",
                )
            quotes[name] = evaluate(data, rows, ids, coords)
        table.update(article_rows(panel, group, role, quotes, keep))
    return table


def main():
    from .feather_quotes import PANELS
    from .recovery_panels import read

    check_seals(
        "FEATHER-TEST", "FEATHER-QUOTE-PLAN", "FEATHER-QUOTE-CODE", "FEATHER-FIT", "FEATHER-QUOTE"
    )
    receipts = records("feather_openings")
    require(tuple(r["panel"] for r in receipts) == tuple(PANELS), "Incomplete study panels")
    for p, r in zip(PANELS, receipts, strict=True):
        audit(p, r)
        print("checked", p, flush=True)
    prior = iter(read())
    rows = defaultdict(list)
    for p, r in zip(PANELS, receipts, strict=True):
        if p in ORIGINAL:
            name, data = next(prior)
            require(name == p, "Wrong section")
        else:
            data = squad(p)
        for tag, v in examples(p, r, data).items():
            rows[tag].extend(v)
        print("graded", p, flush=True)
    stored = archive("feather", rows)
    summary, effects = summarize(stored, SETS)
    write("feather_answers", summary)
    write("feather_differences", effects)
    print("wrote", len(summary), len(effects), flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    replay() if len(sys.argv) > 1 else main()
