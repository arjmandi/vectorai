"""Exact source completion and title resampling. No forecasts are fitted here."""

from dataclasses import dataclass

import numpy as np

from .novel_control_data import TOP, check
from .novel_control_place import CANONICAL, Display


@dataclass(frozen=True)
class Targets:
    book: int
    required: np.ndarray
    eligible: np.ndarray
    groups: list
    flat: np.ndarray
    req: np.ndarray
    query: np.ndarray
    count: int

    @classmethod
    def load(cls, b, annotation, m):
        groups = [[annotation["aligned"][k] for k in row] for row in annotation["target"]]
        need = np.array(list(map(len, groups)), dtype="i")
        check(need.min() > 0 and need.max() <= 4)
        valid = np.array([b != 37 and all(row) for row in groups])
        flat, req, query = [], [], []
        for i, row in enumerate(groups):
            for choices in row:
                for j in choices:
                    check(0 <= j < m)
                    flat.append(i * m + j)
                    req.append(len(query))
                query.append(i)
        return cls(
            b,
            need,
            valid,
            groups,
            np.asarray(flat, dtype="i"),
            np.asarray(req, dtype="i"),
            np.asarray(query, dtype="i"),
            m,
        )

    def ceiling(self, price, limits):
        check(
            (price > 0).all() and len(price) == self.count and limits.shape[0] == len(self.groups)
        )
        hits = np.zeros_like(limits, dtype="B")
        for i, row in enumerate(self.groups):
            # One selected copy can satisfy more than one requirement. Keep those ties.
            items = {}
            for t, choices in enumerate(row):
                for v in choices:
                    items[v] = items.get(v, 0) | (1 << t)
            fee = {0: 0}
            for p, mask in items.items():
                for seen, paid in tuple(fee.items()):
                    updated = seen | mask
                    fee[updated] = min(paid + int(price[p]), fee.get(updated, 1 << 50))
            for j, cap in enumerate(limits[i]):
                hits[i, j] = max(mask.bit_count() for mask, c in fee.items() if c <= cap)
        return hits

    def credited(self, first, levels):
        # Earliest included copy of each required paragraph. levels+1 means absent.
        arrival = np.full(len(self.query), levels + 1, dtype="B")
        np.minimum.at(arrival, self.req, first)
        ok = arrival[:, None] <= np.arange(1, levels + 1)
        offsets = np.r_[0, np.cumsum(self.required[:-1])]
        return np.add.reduceat(ok, offsets, axis=0, dtype="B")

    def hits(self, packed, levels):
        index = packed >> 3
        t = packed & 7
        check(
            not len(index)
            or (index[-1] < len(self.groups) * self.count and np.all(index[1:] > index[:-1]))
        )
        check((t >= 1).all() and (t <= levels).all())
        loc = np.searchsorted(index, self.flat)
        copied = np.r_[index, np.uint32(0xFFFFFFFF)]
        at = np.r_[t, np.uint32(0)]
        first = np.where(copied[loc] == self.flat, at[loc], levels + 1).astype("B")
        return self.credited(first, levels)

    def block_hits(self, ids, blocks, positions):
        check(ids.shape == (len(self.groups), TOP))
        check((np.diff(ids, axis=1) > 0).all() and ids.min() >= 0 and ids.max() < len(blocks) - 1)
        check(
            len(positions) == self.count + 1
            and blocks[-1] == positions[-1]
            and blocks[0] == positions[0] == 0
        )
        check((np.diff(blocks) > 0).all() and (np.diff(positions) > 0).all())
        labels = self.flat % self.count
        first = np.searchsorted(blocks, positions[labels], side="right") - 1
        stop = np.searchsorted(blocks, positions[labels + 1], side="left")
        selected = ids[self.flat // self.count]
        included = ((selected >= first[:, None]) & (selected < stop[:, None])).sum(axis=1)
        return self.credited(np.where(included == stop - first, 1, 2), 1)


def grade(target, views: Display, price):
    n, m = len(target.groups), target.count
    limits = views.limits
    levels = limits.shape[1]
    check(views.costs.shape == (len(views.labels), n, levels))
    check((views.costs <= limits).all() and (views.costs >= 0).all())
    upper = target.ceiling(price, limits)
    counts = []
    results = []
    for i, packed in enumerate(views.choices):
        hits = target.hits(packed, levels)
        check(np.all(hits <= upper))
        results.append(hits)
        # Reconstruct exposure from the actual addresses, independently of native code.
        keys = packed >> 3
        slot = (keys // m) * levels + ((packed & 7) - 1)

        def totals(weights=None, slot=slot):
            return np.cumsum(
                np.bincount(slot, weights=weights, minlength=n * levels).reshape(n, levels), axis=1
            )

        check(np.array_equal(views.costs[i], totals(price[keys % m])))
        counts.append(totals())
    check(views.costs.max() <= 65535 and np.max(counts) <= 65535)
    return dict(
        book=np.full(n, target.book, dtype="i"),
        eligible=target.eligible,
        required=target.required,
        labels=np.asarray(views.labels),
        groups=np.asarray(views.groups),
        hits=np.stack(results, axis=1),
        limit=limits,
        ceiling=upper,
        used=views.costs.transpose(1, 0, 2).astype("uint16"),
        count=np.stack(counts, axis=1).astype("uint16"),
    )


def combine(panels):
    check(len(panels) > 0)
    result = {}
    for k in panels[0]:
        if k in ("labels", "groups"):
            result[k] = panels[0][k]
            check(all(np.array_equal(x[k], result[k]) for x in panels))
        else:
            result[k] = np.concatenate([x[k] for x in panels])
    return result


def check_again(panel, earlier):
    for k in ("book", "eligible", "required"):
        check(np.array_equal(panel[k], earlier[k]), k)
    i = list(panel["labels"]).index(CANONICAL)
    j = list(earlier["names"]).index("separate")
    t = list(earlier["names"]).index("ceiling_separate")
    check(np.array_equal(panel["limit"], np.broadcast_to(earlier["limits"], panel["limit"].shape)))
    for k, x in [("hits", "scores"), ("used", "words")]:
        check(np.array_equal(panel[k][:, i], earlier[x][:, j]), k)
    check(np.array_equal(panel["ceiling"], earlier["scores"][:, t]))


def eligible(panel):
    a = panel["eligible"]
    return dict(
        primary=a,
        all=np.ones_like(a),
        four=a & (panel["required"] == 4),
        four_all=panel["required"] == 4,
    )


def groups(labels, part):
    check(len(labels) == len(set(labels)) == len(part))
    masks = {k: part == k for k in ("share", "common", "full", "role512", "cross32")}
    masks["original"] = labels == CANONICAL
    masks["common_tree"] = np.array([k.startswith("tree_") for k in labels])
    masks["encoders"] = np.array(
        [
            k.endswith("_raw")
            and k.startswith(("book_bm_", "book_dense_", "book_late_", "book_large_"))
            and "fusion" not in k
            for k in labels
        ]
    )
    masks["all_direct"] = (part != "share") & (part != "blocks")
    masks["no_reread"] = np.isin(part, ["common", "full"])
    for k, face in zip(labels, part, strict=True):
        if face == "blocks":
            masks[str(k)] = labels == k
    check(all(np.any(v) for v in masks.values()) and masks["original"].sum() == 1)
    return {k: np.flatnonzero(v) for k, v in masks.items()}


def titles(panel, mask):
    book = panel["book"][mask]
    qty = panel["required"][mask, None, None]
    found = panel["hits"][mask]
    check((found <= qty).all() and (found <= panel["ceiling"][mask, None, :]).all())
    check((panel["used"][mask] <= panel["limit"][mask, None, :]).all())
    measures = dict(
        complete=(found == qty),
        fraction=found / qty,
        any=found > 0,
        used=panel["used"][mask],
        paragraphs=panel["count"][mask],
        fill=panel["used"][mask] / panel["limit"][mask, None, :],
    )
    ids = np.unique(book)
    per_title = {k: np.stack([v[book == t].mean(axis=0) for t in ids]) for k, v in measures.items()}
    avg = {k: v.mean(axis=0) for k, v in measures.items()}
    return ids, per_title, avg


def resample(n, draws=10000, seed=51027):
    check(n >= 2 and draws > 1)
    r = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=draws)
    return np.vstack((np.ones(n), r)).astype("d") / n


def champion(values, idx, labels):
    key = idx[np.argmax(values[:, idx], axis=1)]
    return str(labels[key[0]]), values[np.arange(len(values)), key]


def contrast(x, y, n):
    first, u = x
    second, v = y
    d = (u - v) * 100
    check(len(d) == 10001 and n >= 1)
    lo, hi, wide_lo, wide_hi = np.quantile(d[1:], [0.025, 0.975, 0.025 / n, 1 - 0.025 / n])
    return dict(
        first=first,
        second=second,
        first_pct=100 * u[0],
        second_pct=100 * v[0],
        gain_pp=d[0],
        lo_pp=lo,
        hi_pp=hi,
        width_lo_pp=wide_lo,
        width_hi_pp=wide_hi,
        positive=int((d[1:] > 0).sum()),
        resamples=len(d) - 1,
    )
