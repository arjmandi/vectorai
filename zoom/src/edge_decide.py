"""Choose thresholds without splitting ties. Every decision is made with a strict cutoff."""

from dataclasses import dataclass

import numpy as np

from .edge_law import SCALE


def ratio(a, b):
    return float(a / b) if b else 0.0


def score(n, m, k):
    return dict(
        predicted=int(n),
        truth=int(m),
        ok=int(k),
        precision=ratio(k, n),
        recall=ratio(k, m),
        f1=ratio(2 * k, n + m),
    )


def matches(universe, truth):
    if (np.diff(universe) <= 0).any() or (np.diff(truth) <= 0).any():
        raise ValueError("Check sorted unique addresses")
    pos = np.searchsorted(universe, truth)
    keep = pos < len(universe)
    out = np.zeros(len(universe), dtype=bool)
    idx = pos[keep]
    out[idx[universe[idx] == truth[keep]]] = True
    return out


@dataclass
class Cut:
    price: int | float
    n: int
    ok: int
    total: int

    def summary(self):
        return dict(price=self.price, **score(self.n, self.total, self.ok))

    def better(self, other):
        if self.total != other.total:
            raise ValueError("Different tasks")
        difference = self.ok * (other.n + self.total) - other.ok * (self.n + self.total)
        return difference > 0 or (difference == 0 and self.n < other.n)


def choose(scores, hit, total, floor=0, ceiling=SCALE):
    """Max F1 then fewest claims. Coarse maximizes recall at >=95% precision up to this cut."""
    if (
        scores.ndim != 1
        or scores.shape != hit.shape
        or total <= 0
        or hit.dtype != bool
        or hit.sum() > total
        or not np.isfinite(scores).all()
        or np.any(scores > ceiling)
        or floor >= ceiling
    ):
        raise ValueError("Check proposed cut")
    integer = np.issubdtype(scores.dtype, np.integer)
    if integer and (not isinstance(floor, int) or not isinstance(ceiling, int)):
        raise ValueError("Quantized prices require integer limits")
    order = np.argsort(scores)[::-1]
    order = order[scores[order] > floor]
    v = scores[order]
    ok = np.cumsum(hit[order], dtype=np.int64)
    end = np.r_[np.flatnonzero(v[1:] != v[:-1]) + 1, len(order)] if len(v) else ()

    def threshold(count):
        high = v[count - 1].item()
        low = v[count].item() if count < len(order) else floor
        cut = (high + low) // 2 if integer else (float(high) + float(low)) / 2
        if not low <= cut < high:
            cut = low
        return cut

    best = small = Cut(ceiling, 0, 0, int(total))
    eligible = 0
    for j in end:
        k = int(j)
        good = int(ok[k - 1])
        if good * 20 >= 19 * k and (not eligible or good > ok[eligible - 1]):
            eligible = k
        if good * (best.n + total) > best.ok * (k + total):
            best = Cut(threshold(k), k, good, int(total))
            if eligible:
                small = Cut(threshold(eligible), eligible, int(ok[eligible - 1]), int(total))
    if not small.price >= best.price:
        raise AssertionError("Overview is longer than the selected view")
    for choice in (best, small):
        keep = scores.astype(np.float64) > choice.price if not integer else scores > choice.price
        if (int(keep.sum()), int(hit[keep].sum())) != (choice.n, choice.ok):
            raise ArithmeticError("Threshold rounding changed a choice")
    return best, small


def on_price(scores, yes, total, p):
    s = scores > p
    return Cut(p, int(s.sum()), int(yes[s].sum()), int(total))


def winner(options):
    place = None
    for name in sorted(options):
        if place is None or options[name].better(options[place]):
            place = name
    if place is None:
        raise ValueError("Empty candidates")
    return place


def alternatives(best):
    main = "context.field"
    choices = {k: v for k, v in best.items() if not k.endswith(".field")}
    simple = {k: best[k] for k in ("context.upper", "context.lower")}
    return dict(
        main=main,
        released="released",
        adjusted="adjusted",
        unprojected="context.direct",
        closure=winner(simple),
        strongest=winner(choices),
    )
