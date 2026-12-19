"""Solve for the value of a set of full reads using two predictions from the cheap stage."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import softmax

from .beacon import COST, locate, observation, require
from .opportunity import information
from .rank_forecast import opening

PRICES = (0.0, *(2.0 ** (i / 4) for i in range(-48, 25)))
PREMIUM = (0, 2, 8, 32)
POWERS = (1 << np.arange(8)).astype(np.int32)
MASKS = np.arange(256, dtype=np.int32)
BITS = (MASKS[:, None] & POWERS) > 0
SIZE = BITS.sum(1)
PREFIX = (1 << np.asarray(COST)) - 1
ARMS = tuple(tuple(s) for k in (2, 3, 5) for s in combinations(range(len(COST)), k))


def normalized(x):
    p = np.asarray(x, float)
    require(
        p.ndim == 2
        and p.shape[1] == 8
        and np.isfinite(p).all()
        and p.min() >= 0
        and np.all(p.sum(axis=1) > 0),
        "Bad candidate probabilities",
    )
    return p / p.sum(axis=1, keepdims=True)


def predictors(data):
    """The observation at each candidate, enriched with differences to the strongest rivals."""
    y = observation(data)
    local, _ = information(y, 8)
    q = locate(y)
    i = np.arange(len(q))
    order = opening(y)
    first, second = order[:, 0], order[:, 1]
    prior = y["prior"].astype(float)
    head = y["head"]
    strength = prior + 2 * head[:, :, 2]
    width = y["ends"] - y["starts"]
    match = (y["initial"] == y["initial"][i, q, None]) & (y["last"] == y["last"][i, q, None])
    position = np.argsort(order, axis=1)
    role = np.arange(8)[None, :]
    extra = np.stack(
        [
            match,
            width,
            role == q[:, None],
            position >= 3,
            position,
            prior - prior[i, q, None],
            strength - strength[i, q, None],
            head[:, :, 2] - head[i, q, 2, None],
            head[:, :, 3] - head[i, q, 3, None],
            head[:, :, 4] - head[i, q, 4, None],
            np.log(width / width[i, q, None]),
            y["lengths"] / y["lengths"][i, q, None],
        ],
        axis=-1,
    )
    common = np.column_stack(
        (
            local[i, q],
            local[i, 0],
            q,
            first,
            second,
            prior[:, 0] - prior[:, 1],
            width[i, q],
            strength[i, first] - strength[i, second],
            strength[i, first] - strength[:, 0],
            strength[i, first] - strength[i, q],
            np.take_along_axis(prior, order, axis=1),
            np.take_along_axis(strength, order, axis=1),
            head[i, second, 2:6],
        )
    )
    tiled = np.broadcast_to(common[:, None, :], (*prior.shape, common.shape[1]))
    sites = np.ascontiguousarray(np.concatenate((local, extra, tiled), axis=2), dtype="f")
    direct = np.ascontiguousarray(
        np.column_stack((common, head[:, :, 2:].reshape(len(i), -1), prior, width, y["lengths"])),
        dtype="f",
    )
    require(np.isfinite(sites).all() and np.isfinite(direct).all(), "Nonfinite features")
    return sites.reshape(len(i) * 8, -1), direct


@dataclass(frozen=True)
class Benefit:
    weights: np.ndarray
    fallback: np.ndarray

    def checked(self):
        require(
            self.weights.shape == (len(self.fallback), 8)
            and self.fallback.ndim == 1
            and np.isfinite(self.weights).all()
            and np.isfinite(self.fallback).all()
            and self.weights.min() >= 0
            and self.fallback.min() >= 0
            and np.all(self.fallback <= self.weights.max(1) + 1e-14),
            "Incoherent field",
        )
        return self

    def solution(self, x):
        require(
            x.shape == self.weights.shape
            and np.isfinite(x).all()
            and x.min() >= 0
            and x.max() <= 1,
            "Use purchase probabilities",
        )
        return np.sum(x * self.weights, axis=1) + self.fallback * np.prod(1 - x, axis=1)

    def gradient(self, x):
        self.solution(x)
        keep = 1 - x
        unit = np.ones(len(x))
        left = np.cumprod(np.column_stack((unit, keep[:, :-1])), axis=1)
        right = np.cumprod(np.column_stack((unit, keep[:, 1:][:, ::-1])), axis=1)[:, ::-1]
        return self.weights - self.fallback[:, None] * left * right

    def value(self, masks, price):
        choose = BITS[masks]
        return self.solution(choose.astype(float)) - price * SIZE[masks]

    def prefix(self):
        return np.column_stack(
            (self.fallback, np.cumsum(self.weights, axis=1)[:, np.array(COST[1:]) - 1])
        )

    def buy(self, price, rule="subset"):
        require(np.isfinite(price) and price >= 0, "Negative or nonfinite price")
        v = self.weights - price
        keep = v > 0
        mask = keep @ POWERS
        if rule == "subset":
            accept = np.maximum(v, 0).sum(axis=1) > self.fallback
        elif rule == "greedy":
            accept = v.max(1) > self.fallback
        elif rule == "direct":
            return np.where(mask > 0, mask, POWERS[v.argmax(1)])
        else:
            raise ValueError("Unknown selector")
        return np.where(accept, mask, 0).astype(np.int32)


@dataclass(frozen=True)
class Estimates:
    pointer: np.ndarray
    order: np.ndarray
    winner: np.ndarray
    source: np.ndarray
    raw: np.ndarray
    same: np.ndarray
    losses: np.ndarray

    def check(self):
        n = len(self.pointer)
        require(
            n > 0
            and self.pointer.shape == self.same.shape == (n,)
            and self.pointer.dtype.kind in "iu"
            and self.pointer.min() >= 0
            and self.pointer.max() < 8
            and self.order.shape == (n, 8)
            and np.all(np.sort(self.order, axis=1) == np.arange(8)),
            "Wrong ranks",
        )
        for p in (self.winner, self.source, self.raw):
            require(
                p.shape == (n, 8)
                and np.isfinite(p).all()
                and p.min() >= 0
                and np.max(np.abs(p.sum(1) - 1)) < 1e-8,
                "Probability error",
            )
        require(
            np.isfinite(self.same).all() and self.same.min() >= 0 and self.same.max() <= 1,
            "Invalid agreement prediction",
        )
        require(
            self.losses.shape == (n, 5, 4)
            and np.isfinite(self.losses).all()
            and np.all(self.losses[:, -1] == 0),
            "Invalid direct differences",
        )
        return self

    def field(self, mode, late=0, hard=0):
        require(mode in ("winner", "source", "raw") and min(late, hard) >= 0, "Bad forecast")
        weights = getattr(self, mode) * (
            1 + late * (np.arange(8) >= 3) + hard * (np.argsort(self.order, axis=1) >= 3)
        )
        fallback = self.same * weights[np.arange(len(weights)), self.pointer]
        return Benefit(weights, fallback).checked()

    def direct(self, late, hard):
        return -self.losses @ np.array([1.0, 1.0, late, hard])


def estimate(y, probs, same, losses):
    raw = softmax(y["prior"] + 2 * y["head"][:, :, 2], axis=1)
    return Estimates(
        locate(y),
        opening(y),
        normalized(probs[0]),
        normalized(probs[1]),
        raw,
        np.asarray(same, dtype=float),
        losses,
    ).check()


def prefix_buy(values, menu, price):
    require(tuple(menu) in ARMS and price >= 0, "Unknown fixed menu")
    take = np.asarray(menu)
    payoff = values[:, take] - price * np.asarray(COST)[take]
    return PREFIX[take[payoff.argmax(1)]]


def ordered(y, est, key):
    n = len(est.pointer)
    if key == "retrieval":
        return np.broadcast_to(np.arange(8), (n, 8))
    if key == "locator":
        return est.order
    if key == "learned":
        return np.argsort(-est.winner, axis=1, kind="stable")
    raise ValueError("Invalid ranking")


def buy_count(y, est, key, k):
    require(type(k) is int and 0 <= k <= 8, "Count out of range")
    return POWERS[ordered(y, est, key)[:, :k]].sum(axis=1).astype(np.int32)


def gap(y, est, key, prefix=False):
    require(key in ("locator", "retrieval") and (not prefix or key == "retrieval"), "Bad gap")
    scores = y["prior"] + 2 * y["head"][:, :, 2] if key == "locator" else y["prior"]
    order = ordered(y, est, key)
    values = np.take_along_axis(scores, order, axis=1)
    take = 1 + np.argmax(-np.diff(values, axis=1), axis=1)
    if prefix:
        return PREFIX[np.searchsorted(COST, take)]
    return np.bitwise_or.accumulate(POWERS[order], axis=1)[np.arange(len(order)), take - 1]
