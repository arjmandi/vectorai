"""Give published rankers, local proposals and rescored paragraphs the same displays."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .novel_control_data import CAPS, CHUNK, TOP, check, stamp

POWERS = (0.125, 0.25, 0.5, 1.0, 2.0)
CANONICAL = "path_cost"
EXTERNAL = ("instruct", "plain", "instruct_ip", "plain_ip")
DIRECT = ("bm", "dense", "late", "mixed", "fusion")
ARCHIVE = ("short", "long")


@dataclass(frozen=True)
class ListScore:
    label: str
    group: str
    ids: np.ndarray
    x: np.ndarray
    probability: bool = False


@dataclass(frozen=True)
class Display:
    labels: tuple
    groups: tuple
    choices: list
    costs: np.ndarray
    limits: np.ndarray

    def digest(self, n=None):
        k = len(self.labels) if n is None else n
        check(0 < k <= len(self.labels))
        return stamp(
            dict(
                labels=self.labels[:k],
                groups=self.groups[:k],
                costs=self.costs[:k],
                limits=self.limits,
                **{str(i): u for i, u in enumerate(self.choices[:k])},
            )
        )


def standard(data):
    x = np.asarray(data, dtype="d")
    a = np.mean(x, axis=1, keepdims=True)
    s = np.std(x, axis=1, keepdims=True)
    return (x - a) / np.where(s > 0, s, 1.0)


def fused(parts):
    num = 0.0
    for x in parts:
        order = np.argsort(-x, axis=1, kind="stable")
        rr = np.empty_like(x, dtype="d")
        np.put_along_axis(rr, order, (1.0 / (61 + np.arange(x.shape[1])))[None, :], axis=1)
        num = num + rr
    return num


def signals(data, extra=None):
    f, p, r, paid = [data[k] for k in ("full", "path", "roles", "cross")]
    n, m = f["bm"].shape
    all_ids = np.broadcast_to(np.arange(m, dtype="i"), (n, m)).copy()
    ids = p["ids"].astype("i")

    def options(name, x):
        check(x.shape == (n, m) and np.isfinite(x).all())
        yield ListScore("book_" + name, "full", all_ids, x)
        yield ListScore("pool_" + name, "common", ids, np.take_along_axis(x, ids, axis=1))

    for name in DIRECT:
        value = fused((f["bm"], f["dense"], f["late"])) if name == "fusion" else f[name]
        yield from options(name, value)
    yield ListScore("tree", "common", ids, p["tree"], True)
    yield ListScore("path", "share", ids, p["uses"], True)
    for name in ("bare", "ettin", "ettin400", "large_local", "large_all", "both_local", "both_all"):
        yield ListScore("cross_" + name, "cross32", paid["ids"].astype("i"), paid[name])
    for name in ("baseline", "static_relative", "faces_relative", "z", "combination"):
        x = standard(r["faces_relative"]) + standard(r["z"]) if name == "combination" else r[name]
        yield ListScore("role_" + name, "role512", r["ids"].astype("i"), x)
    if extra is not None:
        for name in EXTERNAL:
            yield from options("large_" + name, extra[name])
        yield from options("large_fusion", fused((f["bm"], extra["instruct"], f["late"])))


def priorities(item, price):
    cost = price[item.ids]
    check((cost > 0).all() and np.isfinite(item.x).all() and item.ids.shape == item.x.shape)
    yield item.label + "_raw", item.x
    log = np.log(cost.astype("d"))
    q = standard(item.x)
    for t in POWERS:
        yield item.label + f"_a{t:g}", q - t * log
    if item.probability:
        yield item.label + "_sqrt", item.x / np.sqrt(cost.astype("d"))
        yield item.label + "_cost", item.x / cost


def build(data, cost, limits, extra=None):
    check(limits.ndim == 2 and limits.shape[0] == len(data["path"]["ids"]))
    labels, groups, choices, bills = [], [], [], []
    place = extension("novel_control").place
    for item in signals(data, extra):
        for label, s in priorities(item, cost):
            packed, bill = place(item.ids, s, cost, limits)
            check(
                bill.shape == limits.shape
                and np.all(bill <= limits)
                and np.all(np.diff(bill, axis=1) >= 0)
            )
            check(len(packed) < 2 or np.all(packed[1:] > packed[:-1]))
            labels.append(label)
            groups.append(item.group)
            choices.append(packed)
            bills.append(bill)
    check(len(labels) == len(set(labels)) == (148 if extra is None else 208))
    return Display(tuple(labels), tuple(groups), choices, np.stack(bills), limits)


def archived(data, words, key, extra=None):
    n = len(data["path"]["ids"])
    return build(data, words, np.tile(np.asarray(CAPS[key], dtype="i"), (n, 1)), extra)


def unpack(packed, n, m, levels):
    raw = packed >> 3
    stage = packed & 7
    check((raw < n * m).all() and np.all((stage >= 1) & (stage <= levels)))
    check(not len(raw) or np.all(raw[1:] > raw[:-1]))
    release = np.zeros((n, m), dtype="B")
    release.ravel()[raw] = stage
    return release


def historic(display, ids, words, codes):
    check(tuple(display.limits[0]) == CAPS["long"])
    j = display.labels.index(CANONICAL)
    release = unpack(display.choices[j], len(ids), len(words), 4)
    place = np.take_along_axis(release, ids, axis=1)
    active = (place[:, None, :] > 0) & (place[:, None, :] <= np.arange(1, 5)[None, :, None])
    check(np.array_equal(np.packbits(active, axis=2), codes), "different placement")
    check(np.array_equal((active * words[ids][:, None, :]).sum(axis=2), display.costs[j]))
    return int(np.sum(active))


def flat_blocks(scores, blocks):
    """Lexicographic assignment is deterministic under ties, followed by source order."""
    check(scores.ndim == 2 and scores.shape[1] == len(blocks) - 1 >= TOP)
    check(np.isfinite(scores).all() and blocks[0] == 0 and 0 < np.diff(blocks)[-1] <= CHUNK)
    check((np.diff(blocks)[:-1] == CHUNK).all())
    order = np.argsort(-scores, axis=1, kind="stable")
    ids = np.sort(order[:, :TOP], axis=1)
    budget = np.diff(blocks)[ids].sum(axis=1, keepdims=True).astype("i")
    boundary = np.take_along_axis(scores, order[:, TOP - 1 : TOP + 1], axis=1)
    ties = int((boundary[:, 0] == boundary[:, -1]).sum()) if scores.shape[1] > TOP else 0
    check((budget > 0).all() and (budget <= TOP * CHUNK).all())
    return ids, budget, ties
