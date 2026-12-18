"""Longer direct comparisons. Retain the true cost of the earlier 32 reviews."""

import numpy as np

from .native import extension
from .novel_control_data import CAPS, VOLUMES, check, stamp
from .novel_control_place import Display, ListScore, priorities, standard
from .reading_budget import log_wait

ARCHIVE = VOLUMES / "fragments"
FIGURES = (
    "old",
    "start",
    "query",
    "doc",
    "parts",
    "full",
    "start_small",
    "start_large",
    "start_both",
    "full_small",
    "full_large",
    "full_both",
    "parts_both",
)
CROSS = ("bare", "ettin", "ettin400", "large_local", "large_all", "both_local", "both_all")
WINNER = "frag_full_large_wait1"


def inputs(b, data):
    with np.load(ARCHIVE / f"response-{b}.npz", allow_pickle=False) as t:
        ids = t["ids"]
    check(np.array_equal(ids, data["path"]["ids"]))
    check(np.array_equal(ids[:, :32], data["cross"]["ids"]))
    scores = {
        name: np.load(ARCHIVE / f"direct-{name}-{b}.npy", allow_pickle=False).astype("d")
        for name in FIGURES
    }
    check(all(x.shape == ids.shape and np.isfinite(x).all() for x in scores.values()))
    return dict(
        ids=ids,
        tree=data["path"]["tree"],
        **{f"review_{k}": data["cross"][k] for k in CROSS},
        **scores,
    )


def ranks(x):
    return np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1, kind="stable")


def priorities_tail(data, words):
    ids = data["ids"]
    lengths = words[ids].astype("d")
    wait = log_wait(lengths, 1024)
    for k in FIGURES:
        label = "frag_" + k
        paid = "_" in k
        local = k.startswith("full")
        group = ("field" if local else "base") + ("_paid" if paid else "_free")
        x = data[k]
        for tag, u in priorities(ListScore(label, group, ids, x), words):
            yield tag, group, u
        yield label + "_odds", group, x - np.log(lengths)
        yield label + "_prob", group, -np.logaddexp(0.0, -x) - np.log(lengths)
        for t in (0.25, 0.5, 0.75, 1, 1.5, 2):
            yield label + f"_wait{t:g}", group, x / t - wait
    tree = data["tree"] / lengths
    for k in CROSS:
        for a in (0.0, 0.25, 0.5, 1.0):
            old = data["review_" + k]
            first = standard(old) - a * np.log(lengths[:, :32]) if a else old
            for tag in ("hybrid", "tree"):
                value = tree.copy()
                if tag == "hybrid":
                    value[:, 32:] = -np.arange(ids.shape[1] - 32, dtype=float)[None, :]
                # Strict priority for the 32. The shared greedy fill still skips oversized items.
                value[:, :32] = first - first.min(axis=1, keepdims=True) + 2.0
                check((value[:, :32].min(axis=1) > value[:, 32:].max(axis=1)).all())
                group = "tail_free" if k == "bare" else "tail_paid"
                yield f"extend_{k}_{tag}_a{a:g}", group, value


def display(data, words):
    ids = np.ascontiguousarray(data["ids"], dtype="i")
    place = extension("novel_control").place
    labels = []
    groups = []
    caps = {name: np.tile(np.asarray(w, dtype="i"), (len(ids), 1)) for name, w in CAPS.items()}
    codes = {k: [] for k in caps}
    bills = {k: [] for k in caps}
    old = None
    for label, group, s in priorities_tail(data, words):
        labels.append(label)
        groups.append(group)
        for k, cap in caps.items():
            c, e = place(ids, s, words, cap)
            codes[k].append(c)
            bills[k].append(e)
        if label == WINNER:
            # The old experiment ties by proposal order. Preserve exactly for this audit.
            limits = np.full((len(ids), 1), 1024, dtype="i")
            x, cost = place(ids, -ranks(s), words, limits)
            old = Display(("independent",), ("field_paid",), [x], cost[None], limits)
    check(old is not None and len(set(labels)) == len(labels) == 238)
    views = {
        k: Display(tuple(labels), tuple(groups), codes[k], np.stack(bills[k]), caps[k])
        for k in caps
    }
    views["independent"] = old
    return views


def compute(b, data, words):
    x = inputs(b, data)
    result = display(x, words)
    record = dict(
        book=b,
        n=len(x["ids"]),
        rules=len(result["long"].labels),
        positions=x["ids"].size,
        inputs=stamp(x),
        **{k: v.digest() for k, v in result.items()},
    )
    return record, result
