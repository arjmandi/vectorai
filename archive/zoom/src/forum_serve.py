"""Score, order and pay for precisely the eligible candidates in one queue."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .access_rank import Stage, buy, rank_data, strata
from .forum_zoom import Seen, deals, feasible, menu, path
from .peer_spend import serve

FIXED = ("full_8", "full_16", "full_32")
PEER = ("adaptive", "one", "withheld")
ACCESS = ("gradient", "area", "direct", "primary_prior", "first_10", "field", "integral")
TITLE = "titles"
ALL = (*FIXED, *PEER, *ACCESS, TITLE)


class Checks:
    """The callback sees exactly the mask of a new purchase."""

    def __init__(self, body, title, request):
        n, m = body.shape
        if n < 1 or n > 50 or m != 32 or body.dtype.kind not in "iu" or (body < 1).any():
            raise ValueError("Check body prices")
        if title is not None and (
            title.shape != body.shape or title.dtype.kind not in "iu" or (title < 1).any()
        ):
            raise ValueError("Check title prices")
        self.request = request
        self.fee = {"body": body, "title": title}
        self.scores = {k: np.full((n, m), np.nan) for k in self.fee}
        self.bill = 0
        self.rounds = 0
        self.shown = 0

    def pay(self, view, mask, cap=None):
        value = self.scores[view]
        price = self.fee[view]
        if (
            price is None
            or mask.shape != value.shape
            or mask.dtype.kind != "b"
            or np.isfinite(value[mask]).any()
        ):
            raise ValueError("Unpriced, invalid or repeated purchase")
        amount = int(price[mask].sum())
        if cap is not None and self.bill + amount > cap:
            raise ValueError("Review over budget")
        if amount:
            x = self.request(view, mask)
            if np.shape(x) != (mask.sum(),) or not np.isfinite(x).all():
                raise ArithmeticError("Wrong number of replies")
            self.bill += amount
            self.shown += len(x)
            self.rounds += 1
            value[mask] = x
        return value[mask]


def original(ids):
    return np.broadcast_to(np.arange(32), ids.shape).copy()


def preserve(ids, scores):
    raw = np.where(np.isfinite(scores), scores, -np.arange(32, dtype=float))
    return np.lexsort((ids, -raw, ~np.isfinite(scores)), axis=1)


@dataclass
class Rules:
    peer: dict
    ridge: dict
    access: object
    policies: dict
    maps: dict


def title_order(ids, rank, log, cap, models):
    title = log.fee["title"]
    d = feasible(title, cap, 8)
    order = original(ids)
    if d == 0:
        return order
    log.pay("title", order < d, cap)
    s = Seen.first(ids, log.scores["title"][:, :d], title, log.fee["body"], rank)
    gain = models[d].predict(s)
    choices = menu(d)
    k = np.array([a.count for a in choices])
    actions = deals(gain, s.price(), cap, k)
    selected = k[actions]
    accept = np.zeros_like(ids, bool)
    np.put_along_axis(accept, s.order, np.arange(d) < selected[:, None], axis=1)
    log.pay("body", accept, cap)
    delta = np.take_along_axis(log.scores["body"], s.order, axis=1) - s.title
    for j in np.unique(actions):
        ix = actions == j
        local = path(s.title[ix], delta[ix], choices[j], s.ids[ix])
        order[ix, :d] = np.take_along_axis(s.order[ix], local, axis=1)
    return order


def prepare(ids, ranks, prices, net):
    """The chosen policies require the prior and the observation laws, no tree prediction."""
    data = rank_data(ranks, prices)
    p = softmax(data @ net.beta, axis=-1)
    return Stage(ids, prices, p, None, None, None, net.off, net.on, strata(prices))


def decide(ids, ranks, log, method, rules):
    n = len(ids)
    if ids.shape != (n, 32) or log.fee["body"].shape != ids.shape:
        raise ValueError("Mismatched positions")
    if method in FIXED:
        width = int(method.split("_")[-1])
        log.pay("body", original(ids) < width)
        return preserve(ids, log.scores["body"])
    if method in PEER:

        def reply(i, j):
            take = np.zeros(ids.shape, bool)
            take[i, j] = True
            log.pay("body", take)
            return log.scores["body"][i, j]

        w, seen, trace = serve(n, 32, 8, rules.peer[method], reply)
        if log.shown > 8 * n or not np.array_equal(seen, log.scores["body"], equal_nan=True):
            raise ArithmeticError("Peer bill differs")
        return preserve(ids, seen)
    fee = log.fee["body"]
    cap = int(fee[:, :16].sum() * 0.5)
    if method == TITLE:
        return title_order(ids, ranks, log, cap, rules.ridge)
    if method not in ACCESS:
        raise ValueError(f"Unknown online arm {method}")
    stage = prepare(ids, ranks, fee, rules.access)
    if method == "first_10":
        order = np.lexsort((ids, -stage.p[:, :-1]), axis=1)
        take = np.argsort(order, axis=1) < 10
        log.pay("body", take)
        return stage.order(log.scores["body"], take, "pooled", "paid")
    name = method
    bids = None
    if method in ("field", "integral"):
        name = "gradient"
        bids = rules.maps[method].draw(stage.p).integral()
    plan = rules.policies[name]
    seen, v, _ = buy(stage, plan, 0.5, lambda t: log.pay("body", t, cap), bids)
    if not np.array_equal(seen, np.isfinite(log.scores["body"])):
        raise ArithmeticError("Purchase record differs")
    return stage.order(v, seen, plan.law, plan.readout)
