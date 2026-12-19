"""Priced releases for independently sized replies. No held-out signals enter this module."""

from dataclasses import dataclass

import numpy as np

from .allowance import choose
from .radius import DIRECT, FACTOR, WIDTHS, norm, predict
from .recovery import SCALE

LAWS = (*FACTOR, *DIRECT)
POLICIES = ("core", "once", "direct", "round", "full", "w64", "w96", "w128")
SCORES = ("copy", "deliver", "plain", "strong", "mix25", "mix50", "mix75")


@dataclass(frozen=True)
class Policy:
    opening: str
    law: str
    mode: str
    cap: int
    premium: int
    score: str

    @property
    def name(self):
        return f"{self.opening}_{self.law}_{self.mode}_{self.cap}_{self.premium}_{self.score}"


def allowed(offer, mode):
    if mode not in POLICIES:
        raise ValueError("Invalid policy")
    legal = offer.valid.copy()
    c = offer.c
    if mode == "full":
        legal[:, :, :3] = False
    elif mode == "once":
        legal[c.r, c.first] = False
    elif mode.startswith("w"):
        w = int(mode[1:])
        get = np.where(c.a["lengths"] <= w, 4, WIDTHS.index(w) + 1)
        legal &= get[:, :, None] == offer.widths
    return legal


def greedy(v, b, cash):
    # At most one option per address. Sort ties by candidate then width.
    n, m = v.shape
    x = np.zeros(n, "i")
    ids = np.flatnonzero(v)
    if not len(ids):
        return x
    price = b.ravel()[ids]
    order = np.argsort(-(v.ravel()[ids] / price), kind="stable")
    for pos in ids[order]:
        i, j = divmod(pos, m)
        if not x[i] and b[i, j] <= cash:
            x[i] = j + 1
            cash -= b[i, j]
            if cash < 3:
                break
    return x


def decisions(offer, prob, groups, mode, cap, premium):
    c = offer.c
    ok = allowed(offer, mode)
    if (
        prob.shape != ok.shape
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1 + 1e-8
        or cap < 0
        or int(cap) != cap
        or premium not in (0, 3, 7, 15, 31)
    ):
        raise ValueError("Invalid auction")
    votes = np.rint(prob * SCALE * (1 + premium * c.stress[:, :, None])).astype("i")
    votes[~ok] = 0
    values = np.zeros((c.n, c.m, 5), "i")
    costs = np.zeros_like(values)
    values[:, :, 1:] = votes
    costs[:, :, 1:] = c.costs
    target = np.full((c.n, c.m), -1, "i")
    charge = np.zeros(c.n, "i")
    gain = 0
    dual = 0.0
    bound = 0.0
    for g in groups:
        if np.any(target[g] != -1) or len(np.unique(g)) != len(g) or not len(g):
            raise ValueError("Repeated or empty group")
        remaining = int(cap * len(g) - offer.first_fee[g].sum())
        if remaining < 0:
            raise ValueError("Opening cost exceeds budget")
        v, b = values[g].reshape(-1, 5), costs[g].reshape(-1, 5)
        if mode == "direct":
            chosen = greedy(v[:, 1:], b[:, 1:], remaining)
            dual = bound = np.nan
        else:
            solution = choose(v, b, remaining, "round" if mode == "round" else "core")
            chosen = solution.actions
            dual += solution.upper / solution.den
            bound += solution.rounded
        ids = np.arange(len(chosen))
        gain += int(v[ids, chosen].sum())
        charge[g] = b[ids, chosen].reshape(len(g), c.m).sum(1)
        if charge[g].sum() > remaining:
            raise ArithmeticError("Verification budget exceeded")
        target[g] = chosen.reshape(len(g), c.m)
    if (target < 0).any():
        raise ValueError("Missing request")
    i, j = np.nonzero(target)
    if not ok[i, j, target[i, j] - 1].all() or (
        mode != "direct" and not bound <= gain <= dual + 1.0e-6
    ):
        raise ArithmeticError("Invalid assignment or certificate")
    return target, charge, np.array([gain, dual, bound]) / SCALE


def dominance(offer, prob):
    # Distinguish declining merit at a larger width from simple ties.
    costs = offer.c.costs
    valid = offer.valid
    beaten = np.zeros_like(valid)
    strictly = np.zeros_like(valid)
    for k in range(4):
        for other in range(4):
            if k == other:
                continue
            feasible = valid[:, :, k] & valid[:, :, other] & (costs[:, :, other] <= costs[:, :, k])
            winning = prob[:, :, other] > prob[:, :, k]
            tied = (prob[:, :, other] == prob[:, :, k]) & (
                (costs[:, :, other] < costs[:, :, k]) | (other < k)
            )
            beaten[:, :, k] |= feasible & (winning | tied)
            strictly[:, :, k] |= feasible & winning & (costs[:, :, other] < costs[:, :, k])
    return dict(
        candidates=valid.sum(),
        dominated=beaten.sum(),
        declines=strictly.sum(),
        addresses=valid.any(2).sum(),
        any_drop=strictly.any(2).sum(),
    )


def contribute(offer, models, i, j, width, replies, opening=False, keys=SCORES):
    """Scores are formed only from the reply being compared and the opening information."""
    c = offer.c
    fees = offer.terminal(i, j, width, replies, opening)
    prior = c.a["prior"][i, j]
    head = c.a["head"][i, j, 2]
    strength = norm(replies)
    out = {}
    for s in ("copy", "deliver"):
        if s in keys or any(z.startswith("mix") for z in keys):
            out[s] = predict(models[s], fees)
    if "plain" in keys:
        out["plain"] = prior + np.where(width > 0, 1.5 * strength, 2 * head + 15)
    if "strong" in keys:
        out["strong"] = prior + np.where(width > 0, 2.25 * strength - 0.5 * head, 2 * head + 22)
    for s in keys:
        if s.startswith("mix"):
            w = int(s[3:]) / 100
            out[s] = w * out["deliver"] + (1 - w) * out["copy"]
    return np.column_stack([out[s] for s in keys])


def choose_final(offer, targets, base, prices):
    # Column zero retains the incumbent even when it was free or a repurchase exists.
    c = offer.c
    if (
        targets.shape != c.full.shape
        or base.shape[0] != c.n
        or prices.shape != (*targets.shape, base.shape[1])
    ):
        raise ValueError("Incorrect paid score shape")
    scores = np.where(targets[:, :, None] > 0, prices, -np.inf)
    if not np.isfinite(base).all() or not np.isfinite(scores[targets > 0]).all():
        raise ValueError("Missing observed score")
    final = np.concatenate([base[:, None, :], scores], axis=1).argmax(1)
    row = c.r[:, None]
    picked = np.where(final == 0, c.first[:, None], final - 1)
    widths = np.where(final == 0, offer.w[:, None], targets[row, picked])
    return picked, widths, final == 0
