"""Optimistic payment for currently unresolved sources with literal exposure checks."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logit

from .data import CACHE
from .guten import check
from .lychee import ARMS, MODES, OPEN
from .lychee_grade import CATALOG
from .mint import TAGS
from .mint_rules import NAMESP, PATHS, RULES
from .papaya_order import prob
from .quince import NAMES
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

ENTRY = 914
check(RULES[ENTRY] == ("rich_4", (2, 32), "peak", "own", 0.5, 1.0))
PREM = ((0, 0), (2, 8), (2, 32), (4, 64))
LAWS = ("prior", "rich", "weak", "half", "blend")
ACTIONS = ("selected", "incumbent")
BUNDLES = ("next", "package")
FIRST = ("old", "fresh", "both")
FOLLOW = ("fresh", "both")
SCALE = (0.25, 0.5, 1.0, 2.0)
DECAY = (0.25, 0.5, 1.0)
GRID = (NAMESP, ACTIONS, LAWS, PREM, BUNDLES, FIRST, FOLLOW, SCALE, DECAY)
MAIN = ("original", "selected", "blend", (2, 32), "package", "both", "fresh", 1.0, 0.5)
CAT = tuple(product(*GRID))
PRIOR = tuple(product(NAMESP, ACTIONS))
TOTAL = len(CAT) + len(PRIOR)
SIZE = 47
BUDGET = (44, 46, 47, 52, 55)
HOME = CACHE / "apricot"


def source(p, conditional, seen):
    """Normalized address masses after signals on and only on the opened positions."""
    check(p.shape == seen.shape and conditional.shape == (2, *p.shape))
    check((p > 0).all() and (p < 1).all() and (p.sum(1) < 1 + 1e-10).all())
    q = np.where(seen[None], conditional, 0.5)
    check(((q > 0) & (q < 1)).all())
    delta = logit(q) - logit(p)
    mix = 0.75 * delta[0] + 0.25 * delta[1]
    flow = np.stack([np.zeros_like(p), delta[0], delta[1], 0.5 * mix, mix])
    masses = p[None] * np.exp(np.where(seen[None], flow, 0.0))
    missing = np.maximum(0, 1 - p.sum(1))
    z = masses.sum(2) + missing
    check((z > 0).all() and np.isfinite(masses).all())
    x = masses / z[:, :, None]
    check(np.allclose(x[0], p, rtol=0, atol=1e-12))
    return x


def indicators(lookup):
    rank = np.argsort(lookup, axis=1)
    check(np.array_equal(np.sort(lookup, axis=1), np.broadcast_to(np.arange(8), lookup.shape)))
    return np.stack([1.0 + u * (np.arange(8) >= 3) + v * (rank >= 3) for u, v in PREM])


def package(gain, next_site, seen):
    """Best mean among packages containing the actual next address."""
    n = len(next_site)
    i = np.arange(n)
    check(seen.shape == (n, 8) and gain.shape[-2:] == (n, 8) and (~seen[i, next_site]).all())
    valid = ~seen
    valid[i, next_site] = False
    best = gain[..., i, next_site]
    others = np.sort(np.where(valid, gain, 0), axis=-1)[..., ::-1]
    c = np.cumsum(others[..., :7], axis=-1)
    rest = np.max((best[..., None] + c) / np.arange(2, 9), axis=-1)
    return np.stack([best, np.maximum(best, rest)], axis=-2)


def request(p, post, seen, site, leader, quality, compact, factors):
    """Action order is [return, source forecast, premium, package, request]."""
    i = np.arange(len(site))
    mass = source(p, post, seen)
    credit = np.ones((len(ACTIONS), len(i), 8))
    credit[:, i, leader] = 1 - compact * quality[None, :]
    check(((credit >= 0) & (credit <= 1)).all())
    gain = credit[:, None, None] * mass[None, :, None] * factors[None, None]
    return package(gain, site, seen)


@dataclass
class Inputs:
    prior: np.ndarray
    weights: np.ndarray
    leader: np.ndarray
    quality: np.ndarray
    signals: np.ndarray
    order: np.ndarray
    compact: np.ndarray

    @classmethod
    def load(cls, method, raw, q, paths, action):
        o, h, *_ = CATALOG[PATHS[method]]
        mode, name, _ = OPEN[o]
        tag = TAGS.index(name)
        m = MODES.index(mode)
        net = ARMS[h][0]
        p = prob(q["source"][NAMES.index("blend_75")])
        leader = raw["leader"].astype(int)
        check(np.array_equal(leader, p.argmax(1)))
        n = len(p)
        compact = np.zeros((len(ACTIONS), n, 8), bool)
        compact[:, :, 0] = True
        compact[0, :, 1:] = action[method, :7, ENTRY].T == 8
        order = paths["order"][h].astype(int)
        check(np.all(np.sort(order, axis=1) == np.arange(8)))
        return cls(
            p,
            indicators(q["opening"]),
            leader,
            raw["qoverlap"][m, tag],
            raw["posterior"][net],
            order,
            compact,
        )

    def evaluate(self, alter=False):
        n = len(self.prior)
        seq = []
        for k in range(8):
            offered = self.order.copy()
            if alter:
                offered[:, k + 1 :] = offered[:, k + 1 :][:, ::-1].copy()
            seen = np.zeros((n, 8), bool)
            seen[np.arange(n)[:, None], offered[:, :k]] = True
            check((seen.sum(1) == k).all())
            p = self.signals if not alter else np.where(seen[None], self.signals, np.nan)
            use = self.compact.copy()
            if alter:
                use[:, :, k + 1 :] = ~use[:, :, k + 1 :]
            seq.append(
                request(
                    self.prior,
                    p,
                    seen,
                    offered[:, k],
                    self.leader,
                    self.quality,
                    use[:, :, k],
                    self.weights,
                )
            )
        x = np.stack(seq, axis=-1)
        check(x.shape == (2, 5, 4, 2, n, 8) and (x >= 0).all() and np.isfinite(x).all())
        check((x[:, :, :, 1] >= x[:, :, :, 0]).all() and np.array_equal(x[0, ..., 0], x[1, ..., 0]))
        return x


def details(i):
    if i >= len(CAT):
        a, b = PRIOR[i - len(CAT)]
        return dict(
            route=a,
            returned=b,
            posterior="prior_queue",
            search=2,
            locator=8,
            offer="old",
            first="old",
            follow="old",
            scale=1.0,
            decay=0.25,
        )
    a, b, belief, (u, v), group, g, h, s, r = CAT[i]
    return dict(
        route=a,
        returned=b,
        posterior=belief,
        search=u,
        locator=v,
        offer=group,
        first=g,
        follow=h,
        scale=s,
        decay=r,
    )


def route(i):
    a, b = (CAT[i] if i < len(CAT) else PRIOR[i - len(CAT)])[:2]
    return NAMESP.index(a), ACTIONS.index(b)


def offers(x, ledger, i):
    a, b = route(i)
    o, h, *_ = CATALOG[PATHS[a]]
    first = ledger["first"][o]
    later = ledger["later"][h]
    if i >= len(CAT):
        return first, later, 1.0, 0.25
    _, _, t, p, g, f, y, s, r = CAT[i]
    z = x[a, b, LAWS.index(t), PREM.index(p), BUNDLES.index(g)]
    u = z[:, 0]
    opening = first if f == "old" else u if f == "fresh" else np.maximum(first, u)
    follow = z[:, 1:] if y == "fresh" else np.maximum(later, z[:, 1:])
    return np.maximum(1e-12, opening), follow, s, r


def path(stage):
    return HOME / (stage + "-offers.npz")


def reopen(stage):
    check_seals("APRICOT-" + stage.upper() + "-OFFERS")
    log = table("apricot_" + stage + "_offers")
    f = path(stage)
    check({r["sha"] for r in log} == {digest(f)})
    with np.load(f) as raw:
        x = raw["offers"]
    check(x.shape[:5] == tuple(map(len, GRID[:5])) and x.shape[-1] == 8)
    return x
