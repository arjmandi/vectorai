"""Change the opening only. The paid locations and votes available at each depth stay fixed."""

import numpy as np

from .beacon import require
from .capacity import VOTES, opening, proposals
from .dividend import LABELS
from .fusion import Decision
from .tilt import weights
from .verdict_policy import Answer

MAIN = "span_queue"
OLD = "queue_primary"
RETURN = "return_only"
RANK = "rank_only"
FREE = "one_exchange_probability"
ROUTES = ("span", "simple", "combined", "earlier")
PLANS = dict(
    span=("span", 16),
    simple=("simple", 16),
    combined=("combined", 16),
    smaller=("span", 15),
    shorter=("span", 14),
    earlier=("earlier", 16),
)
VIEWS = ("span", "simple")
TRIALS = {
    MAIN: ("span", "protected", "exchange"),
    "simple_queue": ("simple", "protected", "exchange"),
    "combined_queue": ("combined", "protected", "exchange"),
    "budget_15_exchange": ("smaller", "protected", "exchange"),
    "budget_14_exchange": ("shorter", "protected", "exchange"),
    **{f"span_{k}": ("span", k, "exchange") for k in VOTES[1:]},
    RETURN: ("earlier", "protected", "exchange"),
    RANK: ("span", "protected", "equilibrium"),
}
CURRENT = tuple(TRIALS) + (FREE,)
JOINT = tuple(TRIALS) + (OLD,)
TERMS = {k: PLANS[v[0]][1] for k, v in TRIALS.items()} | {OLD: 16}
HYBRID = (RETURN, RANK)


def votes(plan):
    return tuple(dict.fromkeys(t for p, t, _ in TRIALS.values() if p == plan))


def bids(base, view, obs, fits):
    previous = view.quotes.access("equilibrium")
    j, prior = proposals(base, previous)
    q, values = obs.observe(base.context, j, True)
    estimates = {k: fits[k].predict(values[k]) for k in VIEWS}
    estimates["combined"] = {
        label: (estimates["span"][label] + estimates["simple"][label]) / 2 for label in LABELS
    }
    w = weights(base.locator, 2, 8)
    result = {k: opening(base.p, w, j, r)["blend"] for k, r in estimates.items()}
    result["earlier"] = prior["blend"]
    require(tuple(result) == ROUTES, "Incomplete prices")
    return j, result, {"exchange": q, "equilibrium": previous}, estimates


def fixed(y, j):
    n = len(j)
    empty = Decision(np.zeros(n, np.uint8), np.zeros(n, np.uint32), np.zeros(n, float))
    return Answer(empty, (2 * j).astype(np.uint8)).checked(y)


def returned(name):
    return TRIALS[name][2] if name != FREE else "exchange"


def ranker(name):
    if name == FREE:
        return "exchange"
    return "equilibrium" if TRIALS[name][0] == "earlier" else "exchange"


def charges(name, n, stops):
    require(name in CURRENT and 0 <= stops <= n, "Invalid opening use")
    require((ranker(name) != returned(name)) == (name in HYBRID), "Unpriced second quote")
    return n + (stops if name in HYBRID else 0)


def collect(y, pointer, served):
    output = {k: served[run][vote] for k, (run, vote, _) in TRIALS.items()}
    output[FREE] = fixed(y, pointer)
    return output
