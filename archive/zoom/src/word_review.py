"""A word limit for the display and a separate inference allowance for review."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .reading_budget import log_wait
from .reading_pack import best, fill
from .withhold import Signal, allocate

WORDS = 1024
BLOCK = 32
SCREENS = ("0.5", "0.75", "1", "1.25", "1.5", "odds", "density", "mass", "complete", "order")
EXACT = ("change", "whole", "count")
SIMPLE = ("uncertain", "boundary", "price", "density", "base", "rank", "early")
ALTERNATIVES = ("fractional", "slots", "pair")
POLICIES = (*EXACT, *SIMPLE, *ALTERNATIVES)


def display(x, words, rule, cap=WORDS):
    if rule in ("mass", "complete"):
        amount = expit(x) if rule == "mass" else np.logaddexp(x, 0.0)
        return best(amount, words, cap)[0]
    if rule not in SCREENS:
        raise ValueError("Check screen")
    if rule == "order":
        z = x
    elif rule == "odds":
        z = x - np.log(words)
    elif rule == "density":
        z = -np.logaddexp(-x, 0.0) - np.log(words)
    else:
        z = x / float(rule) - log_wait(words, WORDS)
    return fill(np.argsort(-z, axis=1, kind="stable"), words, cap, True)


@dataclass
class Screen:
    prior: np.ndarray
    words: np.ndarray
    fee: np.ndarray
    signal: Signal | None = None
    cap: int = WORDS

    def __post_init__(self):
        if (
            self.prior.ndim != 2
            or self.prior.shape != self.words.shape
            or self.fee.ndim != 2
            or len(self.fee) != len(self.prior)
            or not self.fee.size
            or self.fee.shape[1] > self.prior.shape[1]
            or self.prior.shape[1] < 9
            or not np.isfinite(self.prior).all()
            or np.any(self.words <= 0)
            or np.any(self.fee <= 0)
            or self.words.dtype.kind not in "iu"
            or self.fee.dtype.kind not in "iu"
        ):
            raise ValueError("Check bills and hypotheses")
        if self.signal is not None and self.signal.null.shape[:2] != self.fee.shape:
            raise ValueError("Incompatible signals")
        self.width = self.fee.shape[1]
        self.rows = np.arange(len(self.prior))[:, None]

    def gain(self, rule, x=None):
        """Unpaid observations cannot enter this function. x can contain paid updates."""
        if rule not in POLICIES:
            raise ValueError("Unknown observation policy")
        if x is None:
            x = self.prior
        p = expit(np.clip(x, -24, 24))
        u = p[:, : self.width]
        cost = self.words[:, : self.width]
        if rule == "rank":
            return u
        if rule == "early":
            return 1.0 / np.broadcast_to(np.arange(1, self.width + 1), u.shape)
        if rule == "base":
            return u * self.fee
        if rule == "uncertain":
            return u * (1 - u)
        if rule == "density":
            return u / cost
        if rule == "boundary":
            big = np.sort(x, axis=1)
            margin = 0.5 * (big[:, -8] + big[:, -9])
            return np.exp(-np.abs(x[:, : self.width] - margin[:, None]))
        if rule == "price":
            # Critical fractional item of the *whole* display using nominal prior probabilities.
            ratio = p / self.words
            sort = np.argsort(-ratio, axis=1, kind="stable")
            lengths = self.words[self.rows, sort]
            k = np.minimum((np.cumsum(lengths, axis=1) <= self.cap).sum(1), p.shape[1] - 1)
            rate = ratio[np.arange(len(x)), sort[np.arange(len(x)), k]]
            return (
                u * (1 - u) * np.exp(-np.abs(np.log(np.maximum(1e-14, cost * rate[:, None] / u))))
            )
        if self.signal is None:
            raise ValueError("Missing advance model")
        channel = self.signal
        if rule == "pair":
            mass, post = channel.expected(p)
            return (mass * np.abs(post - u[:, :, None])).sum(2)
        method = rule if rule in ("fractional", "slots") else "exact"

        def score(goal):
            return channel.value(p, self.words, self.cap, goal, method)

        if rule == "count":
            return score("mass")
        if rule == "whole":
            return score("complete")
        return score("complete") + 0.5 * score("mass") / np.maximum(1.0, p.sum(1, keepdims=True))

    def fixed(self, k, order):
        if not 0 <= k <= self.width:
            raise ValueError("Invalid depth")
        if order == "early":
            idx = np.broadcast_to(np.arange(self.width), self.fee.shape)
        else:
            idx = np.argsort(-self.gain(order), axis=1, kind="stable")
        mask = np.zeros(self.fee.shape, bool)
        mask[self.rows, idx[:, :k]] = True
        return mask

    def purchase(self, gain, sixteenths, used=None):
        """Allocate separately in each arrival block even in a longer offline replay."""
        if type(sixteenths) is not int or not 1 <= sixteenths <= 16:
            raise ValueError("Incorrect allowance")
        if used is None:
            used = np.zeros(self.fee.shape, bool)
        out = np.zeros(self.fee.shape, bool)
        for start in range(0, len(self.prior), BLOCK):
            ix = slice(start, start + BLOCK)
            a = self.fee[ix]
            left = int(a.sum()) * sixteenths // 16 - int(a[used[ix]].sum())
            out[ix] = allocate(gain[ix], a, left, used[ix])
            assert int(a[out[ix]].sum()) <= left
        return out

    def limits(self, tokens):
        return sum(
            int(self.fee[i : i + BLOCK].sum()) * tokens // 16
            for i in range(0, len(self.prior), BLOCK)
        )
