"""Reference fixed-depth services. The one-call rules may compare one compact proposal."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logit

from .guten import check
from .mint import overlap, words
from .overtake import strength
from .papaya_order import prob
from .rescue import flow
from .tilt import weights

PRODUCT = 31846
ONE = 31874
SAFE = 31404
BOX = 30034
HALF = 48835
SECOND = 54477
PEAK = 55188
SPLIT = 114497
FIXED = (PRODUCT, ONE, SAFE, BOX, HALF, SECOND, PEAK, SPLIT)
CONDITIONAL = (SECOND, PEAK, SPLIT)
COMPACT = (PRODUCT, PEAK, SPLIT)
ADAPTED = (BOX, HALF, SECOND, PEAK)


@dataclass(frozen=True)
class Spec:
    number: int
    source: str
    u: int
    v: int
    calls: int
    network: int

    @classmethod
    def of(cls, k):
        check(k in FIXED)
        source = {
            PRODUCT: "gather_field",
            ONE: "gather_field",
            SAFE: "gather_box",
            BOX: "gather_box",
            HALF: "blend_50",
            SECOND: "conditional",
            PEAK: "conditional",
            SPLIT: "conditional",
        }[k]
        u, v = (0, 0) if k in (PRODUCT, ONE) else (8, 32) if k == SAFE else (2, 8)
        return cls(
            k,
            source,
            u,
            v,
            0 if k == PRODUCT else 2 if k in (HALF, SECOND) else 1,
            -1 if k == PRODUCT else int(k in ADAPTED),
        )


def magnitude(spec, box, rich, weak):
    if spec.source == "gather_box":
        return prob(box)
    if spec.source == "gather_field":
        return prob(rich)
    return prob(flow(weak, rich, 0.5 if spec.number == HALF else 0.75))


def address(spec, p, locator):
    weight = weights(locator, spec.u, spec.v)
    check(p.shape == weight.shape and p.shape[1] == 8 and (p > 0).all() and (p < 1).all())
    return np.argsort(-(p * weight), axis=1, kind="stable")


def second(reader, i, j, raw):
    """The conditional control chooses the next candidate from the first paid response."""
    w = weights(reader.locator, 2, 8)
    q = reader.x.after(i, j, raw)
    cost = np.zeros((len(i), 8))
    score = np.full_like(cost, -np.inf)
    r = np.arange(len(i))
    score[r, j] = reader.prior[i, j] + 1.5 * strength(raw)
    cost[r, j] = (1 - reader.p[i, j]) * q / (1 - q)
    price = reader.bids("trade", i, w, cost, None, score, np.zeros_like(w))
    answer = price.argmax(1)
    check((answer != j).all())
    return answer


def best(prior, i, j, k, x, y):
    check((j != k).all())
    left = prior[i, j].astype("d") + 1.5 * strength(x)
    right = prior[i, k].astype("d") + 1.5 * strength(y)
    return (left > right) | ((left == right) & (j < k))


def shared(text1, text2, tokenize):
    check(len(text1) == len(text2))
    ans = np.empty((len(text1), 3))
    for k, (a, b) in enumerate(zip(text1, text2, strict=True)):
        x = words(tokenize(a))
        y = words(tokenize(b))
        ans[k] = overlap(x, x), overlap(y, y), overlap(x, y)
    return ans


def compact_needed(key, leader, read):
    check(key in (PEAK, SPLIT))
    return leader != read if key == PEAK else np.ones(len(read), bool)


def return_rule(key, p, locator, j, rich, weak, reliability, cheap, same):
    """Specialize MINT 672 and 2381 to depth one. True means keep the paid span."""
    check(key in (PEAK, SPLIT) and p.shape == (len(j), 8))
    n = len(p)
    i = np.arange(n)
    lead = p.argmax(1)
    together = lead == j
    check(same.shape == (n, 3) and np.isfinite(same).all() and ((0 <= same) & (same <= 1)).all())
    check((same[:, 2] <= np.minimum(same[:, 0], same[:, 1])).all())
    check(np.isfinite(cheap).all() and (cheap >= 0).all() and (cheap <= 1).all())
    check((reliability >= 0).all() and (reliability <= 1).all())
    old = p[i, j]
    if key == PEAK:
        belief = logit(rich)
        rate, credit, bonus = 0.5, 0.0, 1.0
    else:
        belief = 0.75 * logit(rich) + 0.25 * logit(weak)
        rate, credit, bonus = 1.0, 2.0, 1.1
    premium = weights(locator, 2, 32)
    a = np.exp(np.log(old) + rate * (belief - logit(old))) * premium[i, j]
    b = np.where(together, a, p[i, lead] * premium[i, lead])
    if key == PEAK:
        x = a * reliability
        y = b * np.where(together, 0.0, cheap)
    else:
        factor = np.where(together, 0.5, 1.0)
        x = a * (reliability * factor)
        y = b * (cheap * factor)
    cross = np.where(together, same[:, 2], 0.0)
    paid = same[:, 0] * x + cross * y + credit * a
    alt = cross * x + same[:, 1] * y + credit * b
    take = paid * bonus >= alt
    if key == PEAK:
        check(take[together].all())
    return take
