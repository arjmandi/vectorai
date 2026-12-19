"""Read addressed quotations and audit display retention through all prices."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .rates import spans

PRICES = (8, 4, 2, 1, 0, -1, -2, -4, -8)


def moving(rates, mate):
    """Count toggles affecting each token as price falls through all distinct values."""
    parent = [None] * len(mate)
    current = None
    toggles = []
    for j, k in enumerate(mate):
        if j < k:
            parent[j] = current
            rate = rates[j]
            if current is not None and current[0] == rate:
                current = current[2]
            else:
                current = (rate, 1 if current is None else current[1] + 1, current)
        else:
            current = parent[k]
        if j % 2 == 0:
            toggles.append(0 if current is None else current[1])
    return np.asarray(toggles, "i")


def aggregate(mask, ptr):
    prefix = np.empty(len(mask) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(mask, out=prefix[1:])
    return np.diff(prefix[ptr])


def intervals(q, first, last):
    return tuple((int(first[i]), int(last[j - 1])) for i, j in spans(q))


def text(source, locations):
    if any(not (0 <= a < b <= len(source)) for a, b in locations) or any(
        b > c for (_, b), (c, _) in zip(locations, locations[1:], strict=False)
    ):
        raise ValueError("Invalid source interval")
    return " ".join(source[a:b] for a, b in locations)


def interval_list(selection, first, last):
    ptr, indices = selection
    return [intervals(indices[a:b], first, last) for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


def equality(a, b):
    if np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]):
        return 0
    if len(a[0]) != len(b[0]):
        raise ValueError("Different row counts")
    result = 0
    for i in range(len(a[0]) - 1):
        p, q = a[0][i : i + 2]
        x, y = b[0][i : i + 2]
        result += int(not np.array_equal(a[1][p:q], b[1][x:y]))
    return result


@dataclass
class View:
    scores: np.ndarray
    ptr: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def load(cls, table):
        return cls(table["values"], table["ptr"], table["left"], table["right"])

    def __post_init__(self):
        if not self.scores.shape[:1] == self.left.shape == self.right.shape or np.any(
            self.right <= self.left
        ):
            raise ValueError("View is missing original coordinates")
        self.lib = extension("rates")
        self.prices, self.mate, self.keep, self.peak, self.rising = self.lib.field(
            self.scores, self.ptr
        )
        self.n = len(self.ptr) - 1
        self.best = []
        self.highest = np.full(self.n, -np.inf)
        for k, (i, j) in enumerate(zip(self.ptr[:-1], self.ptr[1:], strict=True)):
            if i >= j:
                self.best.append(())
                continue
            raw = self.prices[i:j].ravel()
            self.highest[k] = raw.max()
            active = np.flatnonzero(raw == self.highest[k])[:2] + 2 * i
            self.best.append(intervals(active, self.left, self.right))

    def level(self, price):
        events = self.lib.read(self.prices, self.ptr, price)
        return interval_list(events, self.left, self.right)

    def verify(self, prices):
        tree = self.lib.Tree(self.prices, self.ptr)
        floor = float(min(prices))
        reduced = self.lib.Reduced(self.scores, self.ptr, floor)
        short = self.lib.trim(self.prices, self.ptr, floor)
        rows = []
        for price in prices:
            actual = self.lib.read(self.prices, self.ptr, price)
            fast = tree.read(price)
            if fast[-1] > len(self.ptr) - 1 + 2 * len(actual[1]):
                raise ArithmeticError("Too many subtree visits")
            diff = dict(
                direct=equality(actual, self.lib.direct(self.scores, self.ptr, price)),
                reduced=equality(actual, reduced.read(price)),
                tree=equality(actual, fast),
                sparse=equality(actual, self.lib.sparse(*short, floor, price)),
            )
            if diff["tree"] or diff["sparse"]:
                raise ArithmeticError("Index changed the optimum")
            rows.append(dict(price=price, events=len(actual[1]), visits=fast[-1], **diff))
        return rows

    def audit(self, prices):
        if any(x <= y for x, y in zip(prices, prices[1:], strict=False)):
            raise ValueError("Expected strictly decreasing prices")
        toggles = moving(self.prices.ravel().tolist(), self.mate.ravel().tolist())
        if np.any((toggles == 0) != np.isneginf(self.keep)):
            raise ArithmeticError("Wrong lowest fee")
        table = aggregate(toggles >= 2, self.ptr)
        result = dict(
            n=self.n,
            tokens=len(self.keep),
            events=self.scores.size,
            never=int((toggles == 0).sum()),
            ever_lost=int((toggles >= 2).sum()),
            loses=int((table > 0).sum()),
            disappearances=int((toggles // 2).sum()),
            max_toggles=int(toggles.max(initial=0)),
            max_stack=self.peak,
            rising=self.rising,
        )
        held = np.zeros(len(toggles), bool)
        current = held.copy()
        lost_any = held.copy()
        screen = []
        for price in prices:
            active = self.prices > price
            # At row boundaries the previous row contributes even parity.
            shown = (np.cumsum(active)[::2] & 1).astype(bool)
            protected = self.keep > price
            if np.any((shown | held) & ~protected):
                raise ArithmeticError("A protected word disappeared")
            loss = current & ~shown
            lost_any |= loss
            held |= shown
            screen.append(
                dict(
                    price=price,
                    n=self.n,
                    tokens=len(toggles),
                    quoted=int(shown.sum()),
                    displayed=int(held.sum()),
                    continuous=int(protected.sum()),
                    erased=int(loss.sum()),
                    losing=int((aggregate(loss, self.ptr) > 0).sum()),
                    restored=int((shown & ~current & lost_any).sum()),
                )
            )
            current = shown
        result.update(
            grid_lost=int(lost_any.sum()), grid_cases=int((aggregate(lost_any, self.ptr) > 0).sum())
        )
        return result, screen


def also(guess, peak, cut, first):
    """Preserve refusal and always return one span on an accepted input."""
    if not (len(guess) == len(peak) == len(first)):
        raise ValueError("Check proposal lengths")
    return [(v or u) if d > cut else () for v, d, u in zip(guess, peak, first, strict=True)]
