"""Choose source word addresses. Every gap is an excerpt boundary in the reader."""

from dataclasses import dataclass

import numpy as np

from .accounts import field
from .excerpt_kernel import kernel


@dataclass(frozen=True)
class Aim:
    runs: int
    least: int
    target: float
    fee: float
    mention: float
    pair: float
    focus: float = 1.0
    copy: bool = False

    def scores(self, raw):
        v = np.asarray(raw, float)
        if v.ndim != 2 or v.shape[1] != 4 or not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("Invalid credits")
        # A long citation can create many normalized tokens in a single word.
        # Blend expected count with probability of a match to avoid overweighting it.
        site = self.focus * v[:, 0] + (1.0 - self.focus) * v[:, 1]
        site += self.mention * np.minimum(1.0, v[:, 3])
        return site, self.pair * v[:-1, 2]


def solve(scores, cfg, cap, required=(), algorithm=2, proposals=8):
    u, g = cfg.scores(scores)
    return kernel().optimize(
        u, g, cap, cfg.runs, cfg.least, cfg.target, cfg.fee, required, algorithm, proposals
    )


def ribbon(scores, aims, caps=(48, 144), free=False, algorithm=2):
    decisions = []
    for j, cfg in enumerate(aims):
        extra = () if j == 0 or free else decisions[0][0]
        decisions.append(solve(scores[:, 1 if cfg.copy else j], cfg, caps[j], extra, algorithm))
    return decisions


def chain(scores, aim, caps=(48, 144), targets=(20.0, 100.0), policy="prefix"):
    # The fee for starting a run equals a negative site reward and an adjacent bonus.
    u, g = aim.scores(scores)
    n = len(u)
    if n == 0 or min(targets) <= 0 or (np.diff(targets) < 0).any() or (np.diff(caps) < 0).any():
        raise ValueError("Invalid target scale")
    if len(caps) != len(targets) or min(caps) < 0:
        raise ValueError("Check caps")
    unary = u - aim.fee
    links = g + aim.fee
    if policy == "prefix":
        den = field(np.ones(n), unary, links)
    elif policy == "marginal":
        den = unary + 0.5 * (np.r_[links, 0.0] + np.r_[0.0, links])
    elif policy == "word":
        den = u
    else:
        raise ValueError(policy)
    order = np.argsort(-den, kind="stable")[: max(caps)]
    rank = np.full(n, n, int)
    rank[order] = np.arange(len(order))
    paid = np.maximum(rank[1:], rank[:-1])
    extra = np.bincount(paid, weights=links, minlength=n + 1)[: len(order)]
    benefit = np.r_[0.0, np.cumsum(unary[order] + extra)]
    upper = np.r_[0.0, np.cumsum(den[order])]
    result = []
    prev = 0
    for target, cap in zip(targets, caps, strict=True):
        ok = np.arange(prev, min(cap, n) + 1)
        choose = ok[(benefit[ok] / (target + ok)).argmax()]
        bound = float(np.max(upper[ok] / (target + ok))) if policy == "prefix" else np.nan
        result.append((sorted(order[:choose].tolist()), benefit[choose] / (target + choose), bound))
        prev = choose
    return result
