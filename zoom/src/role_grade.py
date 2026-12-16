"""Scoring displays by the set of annotations shown, including alternative locations."""

from dataclasses import dataclass

import numpy as np

from .role_policy import CAPS

PRIMARY = "faces_relative"
LAWS = ("roles", "tied", "broken", "same_temp")
RULES = ("dynamic", "marginal", "share")
TEMPS = (0.65, 0.85, 1.0, 1.25, 1.6, 2.0)
STRENGTH = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PRICES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
MEASURE = ("complete", "fraction")


@dataclass
class Labels:
    title: np.ndarray
    count: np.ndarray
    mapped: np.ndarray
    unique: np.ndarray
    hits: np.ndarray
    visible: np.ndarray

    def validate(self):
        n = len(self.count)
        if (
            self.count.shape != (n,)
            or not n
            or np.any((self.count < 1) | (self.count > 4))
            or self.unique.shape != (n,)
            or self.mapped.shape != (n,)
            or self.mapped.dtype != bool
            or self.unique.dtype != bool
            or self.title.shape != (n,)
            or np.any(self.unique & ~self.mapped)
            or self.hits.ndim != 2
            or len(self.hits) != n
            or self.hits.dtype.kind not in "ui"
            or np.any(self.hits < 0)
            or np.any(self.hits >= (1 << self.count.astype(int))[:, None])
            or self.visible.shape != (n, 4)
            or self.visible.dtype.kind != "i"
            or self.visible.min() < -1
            or self.visible.max() >= self.hits.shape[1]
        ):
            raise ValueError("Check annotation panel")
        complete = self.unique
        index = self.visible[complete]
        bits = self.hits[complete]
        k = (index >= 0).sum(axis=1)
        if (
            np.any(k > self.count[complete])
            or np.any(k != (bits > 0).sum(1))
            or np.any(np.take_along_axis(bits, index, axis=1)[index >= 0] == 0)
            or np.any((bits != 0) & (np.bitwise_count(bits) != 1))
        ):
            raise ValueError("Visible targets disagree")
        return self

    def populations(self):
        primary = self.mapped & (self.title != 37)
        return {
            "primary": primary,
            "four": primary & (self.count == 4),
            "one": primary & (self.count == 1),
            "corrected": self.mapped,
            "all": np.ones(len(primary), bool),
            "unique": self.unique & (self.title != 37),
            "multi_visible": self.unique & (self.title != 37) & ((self.visible >= 0).sum(1) >= 2),
        }

    def measure(self, bill, words, mode):
        if (
            mode not in CAPS
            or words.shape != self.hits.shape
            or words.dtype.kind not in "ui"
            or np.any(words <= 0)
        ):
            raise ValueError("Check task")
        extent = int(bill.count.max())
        idx = bill.order[:, :extent]
        bits = np.take_along_axis(self.hits, idx, axis=1)
        reset = np.zeros((len(words), 1), dtype=np.uint8)
        mask = np.column_stack([reset, bits])
        trace = np.bitwise_or.accumulate(mask, axis=1)
        n = np.bitwise_count(np.take_along_axis(trace, bill.count, axis=1)).astype(int)
        sizes = np.take_along_axis(words, idx, axis=1)
        total = np.column_stack([reset, np.cumsum(sizes, axis=1)])
        lines = np.take_along_axis(total, bill.count, axis=1)
        if np.any(n > self.count[:, None]) or np.any(np.diff(n, axis=1) < 0):
            raise ArithmeticError("Lost evidence")
        if not np.array_equal(bill.count if mode == "rank" else lines, bill.spent):
            raise ArithmeticError("Uncharged text")
        return dict(
            complete=n == self.count[:, None],
            fraction=n / self.count[:, None],
            any=n > 0,
            words=lines,
            items=bill.count,
            p_full=bill.success,
            p_part=bill.fraction,
        )


def visible(hit, ok):
    if hit.ndim != 2 or len(hit) != len(ok) or ok.dtype != bool:
        raise ValueError("Invalid alignment")
    out = np.full((len(hit), 4), -1, "i")
    for j in np.flatnonzero(ok):
        idx = np.flatnonzero(hit[j])
        if len(idx) > 4:
            raise ValueError("Unexpected number of labels")
        out[j, : len(idx)] = idx
    return out


def average(values, group, mask):
    if not mask.any() or mask.shape != group.shape or len(values) != len(mask):
        raise ValueError("No matching observations")
    return np.mean([values[mask & (group == b)].mean(0) for b in np.unique(group[mask])], axis=0)


def choose_laws(rows):
    if len(rows) != len(TEMPS) * len(STRENGTH) or not np.isfinite([r["loss"] for r in rows]).all():
        raise ValueError("Incomplete likelihood table")

    def best(special):
        return min(
            (r for r in rows if (r["beta"] > 0) == special),
            key=lambda v: (v["loss"], v["beta"], v["T"]),
        )

    pos = best(True)
    zero = best(False)
    return {
        "roles": (pos["T"], pos["beta"]),
        "tied": (zero["T"], 0.0),
        "broken": (pos["T"], pos["beta"]),
        "same_temp": (pos["T"], 0.0),
    }


def choose_price(rows):
    if set(r["price"] for r in rows) != set(PRICES) or len(rows) != len(PRICES):
        raise ValueError("Incomplete tariff")
    return min(rows, key=lambda r: (-r["reward"], r["price"]))


def contrasts():
    dynamic = "roles_dynamic"
    result = [("roles", v, "loss") for v in ("tied", "broken")]
    for other in ("tied_dynamic", "broken_dynamic", PRIMARY, "roles_marginal", "roles_share"):
        result.extend((dynamic, other, metric) for metric in MEASURE)
    result.extend(
        (PRIMARY, k, "complete")
        for k in (
            "faces_mean",
            "faces_local",
            "vector_relative",
            "static_relative",
            "original_relative",
            "baseline",
        )
    )
    if len(result) != 18:
        raise ArithmeticError("Changed family")
    return result
