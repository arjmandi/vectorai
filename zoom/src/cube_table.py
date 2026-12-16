"""Replay the numerical part of the four-source study without literal text."""

import csv
from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np

from .data import RESULTS

TIMES = ("seconds", "first", "prepare")
DRAWS = 20000
SEED = 5971


@dataclass(frozen=True)
class Table:
    item: np.ndarray
    book: np.ndarray
    price: np.ndarray
    grades: np.ndarray
    em: np.ndarray
    unknown: np.ndarray
    output: np.ndarray
    seconds: np.ndarray
    first: np.ndarray
    prepare: np.ndarray

    def __post_init__(self):
        n = len(self.book)
        if (
            not n
            or self.item.shape != (n,)
            or self.book.shape != (n,)
            or np.any(self.item // 100000 != self.book)
            or len(set(self.item)) != n
            or not np.all(np.diff(self.item) > 0)
            or any(t.shape != (n, 16) for k, t in vars(self).items() if k not in ("item", "book"))
            or self.price.min() <= 0
            or self.output.min() <= 0
            or self.output.max() > 80
            or not np.all((0 <= self.prepare) & (self.prepare <= self.first))
            or not np.all((0 < self.first) & (self.first <= self.seconds))
            or not np.isfinite(self.seconds).all()
            or not all(type(v) is F and 0 <= v <= 1 for v in self.grades.flat)
            or self.unknown.dtype.kind != "b"
            or np.any(self.grades[self.unknown] != F(0))
            or np.any(self.em[self.unknown])
        ):
            raise ValueError("Invalid answer table")

    def subset(self, take):
        return Table(**{k: v[take] for k, v in vars(self).items()})

    @property
    def n(self):
        return len(self.book)

    @property
    def f1(self):
        return self.grades.astype(float)


def read(phase):
    if phase not in ("pilot", "test"):
        raise ValueError("Use pilot or test")
    with (RESULTS / f"cube_{phase}_responses.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    with (RESULTS / f"cube_{phase}_inputs.csv").open(newline="") as src:
        q = sorted(csv.DictReader(src), key=lambda x: (int(x["item"]), int(x["mask"])))
    if len(rows) != (464 if phase == "test" else 2) * 16:
        raise ValueError("Unexpected count")
    for j, (x, y) in enumerate(zip(rows, q, strict=True)):
        if int(x["mask"]) != j % 16 or any(
            x[k] != y[k] for k in ("book", "item", "tokens", "mask", "slot", "size")
        ):
            raise ValueError("Changed source order or cost")

    def col(k, cast=int):
        return np.array([cast(x[k]) for x in rows]).reshape(-1, 16)

    truth = np.array([F(int(x["numerator"]), int(x["denominator"])) for x in rows]).reshape(-1, 16)
    if not np.all(truth.astype(float) == col("f1", float)):
        raise ArithmeticError("Non-reproducible F1")
    if len(set(col("book")[:, 0])) != (19 if phase == "test" else 1):
        raise ValueError("Unexpected number of works")
    return Table(
        col("item")[:, 0],
        col("book")[:, 0],
        col("tokens"),
        truth,
        col("em"),
        col("abstain").astype(bool),
        col("generated"),
        *(col(k, float) for k in TIMES),
    )


def resamples(book, count=DRAWS):
    """Row zero is observed. Subsequent rows are paired draws across works."""
    b, ids = np.unique(book, return_inverse=True)
    if not len(b) or count < 1:
        raise ValueError("Need books and draws")
    rng = np.random.default_rng(SEED)
    z = rng.integers(len(b), size=(count, len(b)))
    draws = np.vstack([np.ones(len(b), int), *[np.bincount(r, minlength=len(b)) for r in z]])
    return ids, draws


def intervals(x, family=1):
    y = np.asarray(x)
    if y.ndim != 1 or len(y) <= 1 or not np.all(np.isfinite(y)) or family < 1:
        raise ValueError("Incorrect bootstrap")
    tails = [0.025, 0.975, 0.025 / family, 1 - 0.025 / family]
    lo, hi, low, high = np.quantile(y[1:], tails)
    return dict(observed=y[0], lower=lo, upper=hi, adjusted_lower=low, adjusted_upper=high)
