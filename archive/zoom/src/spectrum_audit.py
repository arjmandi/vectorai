"""Stop a paid reading with a calibrated maximum over incorrect prefixes."""

import math
from fractions import Fraction

import numpy as np

from .spectrum_reader import CUT, DEPTH
from .vertex_score import group

PRIMARY = "half"
TEMPERATURE = {
    PRIMARY: (0.5, True),
    "quarter": (0.25, True),
    "unit": (1.0, True),
    "margin": (0.0, True),
    "flat": (0.5, False),
    "edge": (0.0, False),
}
RULES = (*TEMPERATURE, "gap", "count")
DEPTHS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
EARLY = DEPTHS[:-1]
SCHEMES = ("works", "pool", "weighted", "strict")
SEED = 58124
SAMPLE = 128
EPSILON = Fraction(1, 20)


def rank(s=SAMPLE, epsilon=EPSILON, delta=EPSILON):
    """Integer tolerance limit. Return s+1 if no finite order statistic suffices."""
    if type(s) is not int or not 1 <= s <= 10000:
        raise ValueError("Check draw count")
    e, p = Fraction(str(epsilon)), Fraction(str(delta))
    if not 0 < e < 1 or not 0 < p < 1:
        raise ValueError("Error rates must lie strictly inside (0,1)")
    a, b = e.denominator - e.numerator, e.numerator
    stop = p.numerator * e.denominator**s
    z = 0
    for j in range(s, -1, -1):
        z += math.comb(s, j) * a**j * b ** (s - j)
        if z * p.denominator > stop:
            return j + 1
    raise ArithmeticError("Incomplete binomial mass")


def draw(books, rng, size=SAMPLE):
    """Uniform work, then uniform arrival within the work, independently each time."""
    if books.ndim != 1 or not len(books) or books.dtype.kind not in "iu" or size <= 0:
        raise ValueError("Missing or invalid edition identifiers")
    w = group(books)
    names = np.unique(w)
    indices = [np.flatnonzero(w == n) for n in names]
    return np.fromiter(
        (rng.choice(indices[rng.integers(len(names))]) for _ in range(size)), int, size
    )


def quantile(scores, books, scheme):
    """Sort once, with exact weight totals even for unequal cluster sizes."""
    s = np.asarray(scores, "d")
    b = np.asarray(books)
    if (
        s.ndim != 1
        or not len(s)
        or b.shape != s.shape
        or b.dtype.kind not in "iu"
        or np.isnan(s).any()
        or scheme not in SCHEMES
    ):
        raise ValueError("Check rule or calibration sample")
    alpha = Fraction(1, 8) if scheme == "works" else EPSILON
    if scheme == "pool":
        k = math.ceil((len(s) + 1) * (1 - alpha))
        return float(np.sort(s)[k - 1]) if k <= len(s) else math.inf
    _, labels, counts = np.unique(group(b), return_inverse=True, return_counts=True)
    total = math.lcm(*map(int, counts))
    w = [total // int(h) for h in counts]
    m = len(w) + int(scheme != "weighted")
    bound = (1 - alpha) * total * m
    seen = 0
    for j in np.argsort(s):
        seen += w[labels[j]]
        if seen >= bound:
            return float(s[j])
    return math.inf


def audit_threshold(scores):
    """One entry per draw. Sampled more than once means counted more than once."""
    s = np.asarray(scores, "d")
    if s.ndim != 1 or not len(s) or np.isnan(s).any():
        raise ValueError("Invalid sample")
    k = rank(len(s))
    return float(np.partition(s, k - 1)[k - 1]) if k <= len(s) else math.inf


def safety(rule, cheap, paid):
    """Only the currently paid rich prefix enters this statistic."""
    m = len(paid)
    if rule == "count":
        return float(m)
    if rule == "gap":
        return float(cheap[CUT - 1] - cheap[m])
    t, correct = TEMPERATURE[rule]
    b = np.partition(paid, m - CUT)[m - CUT]
    shift = float(np.mean(paid - cheap[:m])) if correct else 0.0
    suffix = cheap[m]
    if t:
        suffix = suffix + t * math.log(np.exp((cheap[m:] - suffix) / t).sum())
    return float(b - shift - suffix)


def inspect(ids, cheap, rich):
    """A complete calibration run in cheap order. Return the last required rank and scores."""
    if (
        ids.shape != (DEPTH,)
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != DEPTH
        or ids.min() < 0
        or cheap.shape != ids.shape
        or rich.shape != ids.shape
        or not np.isfinite(cheap).all()
        or not np.isfinite(rich).all()
        or not np.array_equal(np.lexsort((ids, -cheap)), np.arange(DEPTH))
    ):
        raise ValueError("Expected a complete panel in cheap order")
    last = int(np.lexsort((ids, -rich))[:CUT].max()) + 1
    a = np.asarray([[safety(k, cheap, rich[:m]) for m in EARLY] for k in RULES])
    if not np.isfinite(a).all():
        raise ArithmeticError("Nonfinite safety level")
    wrong = np.array(EARLY) < last
    z = a[:, wrong].max(1, initial=-np.inf)
    return last, a, z


def calibrate(ids, cheap, rich, rule):
    """For a live audit charge only the chosen stopping statistic."""
    last = int(np.lexsort((ids, -rich))[:CUT].max()) + 1
    return max((safety(rule, cheap, rich[:m]) for m in EARLY if m < last), default=-math.inf)


def acquire(rule, threshold, cheap, read):
    """The live reader has no array of unobserved values. Read each block once."""
    if rule not in RULES or math.isnan(threshold) or cheap.shape != (DEPTH,):
        raise ValueError("Invalid stopping rule")
    paid = np.empty(DEPTH, "d")
    start = 0
    for m in DEPTHS:
        v = read(start, m)
        if v.shape != (m - start,) or not np.isfinite(v).all():
            raise ValueError("Incorrect paid response")
        paid[start:m] = v
        if m == DEPTH or safety(rule, cheap, paid[:m]) > threshold:
            return paid[:m]
        start = m
    raise ArithmeticError("Missing full stop")


def depths(safety_table, threshold):
    """Offline replay. Do not query such a table in service."""
    a = np.asarray(safety_table, "d")
    if a.ndim < 1 or a.shape[-1] != len(EARLY) or not np.isfinite(a).all():
        raise ValueError("Every early stopping point must be present")
    t = np.asarray(threshold, "d")
    if np.isnan(t).any():
        raise ValueError("NaN threshold")
    good = a > t[..., None]
    return np.where(good.any(axis=-1), np.array(EARLY)[good.argmax(axis=-1)], DEPTH)
