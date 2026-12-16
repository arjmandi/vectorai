"""Choose word-bounded readings or fixed numbers of source locations."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .reading_budget import log_wait
from .reciprocal import Graph

COUPLED = ("gradient", "one", "separate", "smooth", "flow", "flow_one", "incoming")
BASE = ("start", "contextual", "filtered", "shortlist", "direct")
MATCHED = "one_matched"
STRENGTH = (0.25, 1.0, 4.0, 16.0, 64.0)
PRICES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
COUNTS = (8, 16, 32, 64, 512)
WIDTHS = (128, 512, 1024, 4096)
GOAL = 32


@dataclass
class Reading:
    ids: np.ndarray
    scores: np.ndarray

    def order(self, k=None):
        n = len(self.ids)
        if self.scores.shape != (n,) or not np.isfinite(self.scores).all():
            raise ValueError("Invalid address score")
        if k is None or k >= n:
            return np.lexsort((self.ids, -self.scores))
        if k < 1:
            raise ValueError("Invalid length")
        level = np.partition(self.scores, n - k)[n - k]
        use = np.nonzero(self.scores >= level)[0]
        return use[np.lexsort((self.ids[use], -self.scores[use]))[:k]]

    def rank(self, k):
        return self.ids[self.order(k)]

    def price(self, words, price):
        return Reading(self.ids, self.scores - price * log_wait(words[self.ids], 1024))

    def menu(self, words, price, single=False):
        if not np.isfinite(price) or price < 0:
            raise ValueError("Bad word price")
        order = self.price(words, price).order()
        idx = self.ids[order]
        costs = words[idx]
        return admit(idx, costs, (1024,), 32) if single else admit(idx, costs, WIDTHS)


def admit(ids, costs, limits, max_items=None):
    if len(ids) != len(costs) or not len(ids) or min(limits) < 1:
        raise ValueError("Incompatible costs")
    least = int(costs.min())
    if least <= 0 or np.any(np.diff(limits) <= 0):
        raise ValueError("Invalid charges or view sizes")
    room = len(ids) if max_items is None else int(max_items)
    present = np.zeros(len(ids), bool)
    selected, levels = [], []
    spent = 0
    for limit in limits:
        for i, cost in enumerate(costs):
            if limit - spent < least or len(selected) >= room:
                break
            if not present[i] and cost <= limit - spent:
                spent += int(cost)
                selected.append(i)
                present[i] = True
        levels.append(len(selected))
    return ids[np.array(selected, dtype=int)], np.asarray(levels, "i")


def logistic(x):
    return expit(np.asarray(x, "d").clip(-24, 24))


class Predictions:
    def __init__(self, x, j, stored):
        self.ids = stored["ids"][j]
        self.count = int(stored["count"][j])
        p = logistic(stored["marginal"][j])
        self.base = dict(
            start=Reading(x.ids[j], x.scores[j].astype(float)),
            contextual=Reading(x.ids[j], x.original[j].astype(float)),
            filtered=Reading(self.ids[: self.count], x.scores[j, x.cost[j] >= 30].astype(float)),
            shortlist=Reading(self.ids[: self.count], np.log(p[: self.count])),
            direct=Reading(self.ids, np.log(p)),
        )
        self.graph = Graph(p, logistic(stored["linked"][j]))
        self.states = {
            "gradient": self.graph.gradient(),
            "flow": self.graph.flow(),
            "smooth": self.graph.gradient(True),
            "separate": Graph(p, logistic(stored["separate"][j])).gradient(),
        }

    def solve(self, selected):
        if not set(COUPLED) <= set(selected) or not set(selected.values()) <= set(STRENGTH):
            raise ValueError("Check chosen strengths")
        logs, out, memo = [], dict(self.base), {}
        for name in selected:
            s = selected[name]
            if name == "incoming":
                y = np.log(self.graph.p + s * self.graph.incoming())
            else:
                parent = {
                    "one": "gradient",
                    MATCHED: "gradient",
                    "flow_one": "flow",
                }.get(name, name)
                state = self.states[parent]
                if (parent, s) not in memo:
                    z, early, residual = state.solve(s)
                    memo[parent, s] = z, early
                    is_flow = parent == "flow"
                    change = abs(z - early)
                    mass = abs(z.sum() - state.start.sum()) if is_flow else 0.0
                    if residual > 1e-6 or mass > 1e-7:
                        raise ArithmeticError("Unreliable sparse solution")
                    logs.append(
                        dict(
                            equation=parent,
                            strength=s,
                            nodes=len(z),
                            residual=residual,
                            first_error=state.error(early, s),
                            displacement=change.sum() if is_flow else change.max(),
                            mass=mass,
                        )
                    )
                z, early = memo[parent, s]
                y = z if parent == name else early
                if parent == "flow":
                    y = np.log(y)
            out[name] = Reading(self.ids, y)
        return out, logs
