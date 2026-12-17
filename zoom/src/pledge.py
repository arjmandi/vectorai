"""What can be decided about an optional quotation before seeing its words?"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .beacon import require
from .dividend import address, separate
from .overtake import FEES, Reader
from .tilt import weights
from .trail import Access

# Context.inputs emits a six-number new packet, a six-number old one, the two
# widths, 15 comparisons, then the original retrieval and phrase observations.
# Nothing in this vector's unknown coordinates may enter the prior predictors.
VISIBLE = np.array([*range(6, 12), 13, *range(29, 90)], dtype=int)
KINDS = ("surplus", "probability", "direct")
CUTS = (0, 10, 25, 50, 100, 200, 400, 1000)
PRIMARY = "surplus_50"
CONTROL = "probability_0"
ALWAYS = "surplus_1000"
NAMES = (PRIMARY, "bound", "probability_batched", "direct_batched") + tuple(
    f"{key}_{c}" for key in KINDS for c in CUTS if f"{key}_{c}" != PRIMARY
)


def leaf_limits(leaves, bits):
    """Minimum and maximum compatible value as a function of any placeholder leaf."""
    require(len(leaves) == 1 << len(bits) and np.isfinite(leaves).all(), "Not an oblivious tree")
    idx = np.arange(len(leaves))
    signature = idx & sum(1 << k for k, keep in enumerate(bits) if keep)
    lo = np.full(len(leaves), np.inf)
    hi = np.full(len(leaves), -np.inf)
    np.minimum.at(lo, signature, leaves)
    np.maximum.at(hi, signature, leaves)
    return lo[signature], hi[signature]


@dataclass(frozen=True)
class Envelope:
    lo: np.ndarray
    hi: np.ndarray
    bias: float
    scale: float

    @classmethod
    def load(cls, config, visible=VISIBLE):
        """Read only real, symmetric trees with no categorical statistics."""
        inventory = config["features_info"]
        require(set(inventory) == {"float_features"}, "Expected only float features")
        names = {x["feature_index"]: x["flat_feature_index"] for x in inventory["float_features"]}
        a, b = [], []
        for t in config["oblivious_trees"]:
            keep = []
            for split in t["splits"] or ():
                require(split["split_type"] == "FloatFeature", "Non-numeric question split")
                keep.append(names[split["float_feature_index"]] in visible)
            v, w = leaf_limits(t["leaf_values"], keep)
            a.append(v)
            b.append(w)
        width = max(map(len, a))
        scale, biases = config["scale_and_bias"]
        require(
            len(biases) == 1 and np.isfinite([scale, *biases]).all() and scale > 0,
            "Unsupported link function",
        )

        def matrix(rows):
            return np.stack([np.pad(t, (0, width - len(t)), constant_values=np.nan) for t in rows])

        return cls(matrix(a), matrix(b), biases[0], scale)

    def range(self, leaves):
        require(
            leaves.ndim == 2
            and leaves.shape[1] == len(self.lo)
            and leaves.dtype.kind in "iu"
            and (leaves >= 0).all()
            and (leaves < self.lo.shape[1]).all(),
            "Invalid leaf paths",
        )

        def evaluate(table):
            pick = table[np.arange(len(table)), leaves]
            require(np.isfinite(pick).all(), "Unknown leaf")
            return expit(pick.sum(1) * self.scale + self.bias)

        return evaluate(self.lo), evaluate(self.hi)


def lower(gain, harm):
    """A lower bound for the hybrid from the smallest gain and greatest harm."""
    return 0.5 * (gain + np.maximum(0.0, gain - harm))


def opportunity(risk, threshold):
    require(
        np.isfinite(threshold) and threshold > 0 and np.isfinite(risk).all() and (risk >= 0).all(),
        "Invalid continuation price",
    )
    return np.maximum(0.0, 1.0 - risk / threshold)


def dispatch(available, scores, certified):
    require(
        set(scores) == set(KINDS)
        and available.shape == certified.shape
        and available.dtype == certified.dtype == bool
        and not np.any(certified & ~available)
        and all(
            t.shape == available.shape and (t >= 0).all() and (t <= 1).all()
            for t in scores.values()
        ),
        "Invalid pre-observation scores",
    )
    include = {f"{k}_{j}": available & (scores[k] > j / 1000) for k in KINDS for j in CUTS}
    require(np.array_equal(include[CONTROL], available), "Expected strictly positive probability")
    include["bound"] = available & ~certified
    cost = include[PRIMARY].sum()
    allowed = np.flatnonzero(available)
    for k in KINDS[1:]:
        idx = allowed[np.argsort(-scores[k][allowed], kind="stable")[:cost]]
        m = np.zeros_like(available)
        m[idx] = True
        include[k + "_batched"] = m
    require(len(include) == len(NAMES) == len(set(NAMES)), "Missing cutoffs")
    return {k: include[k] for k in NAMES}


@dataclass
class Proposal:
    j: np.ndarray
    a: np.ndarray
    b: np.ndarray
    placeholder: np.ndarray
    x: np.ndarray
    threshold: float

    @classmethod
    def make(cls, reader, schedule):
        rule = schedule.policy
        j = address(reader.p, reader.x.leader, schedule.site)
        w = weights(reader.locator, rule.u, rule.v)
        a, b = separate(reader.p, w, j)
        i = np.arange(len(j))
        home = reader.y["head"][i, j]
        fake = reader.context.inputs(i, j, home)
        require(fake.shape == (len(j), 90), "Changed initial feature width")
        x = np.column_stack((fake[:, VISIBLE], reader.p, j, a, b, reader.missing, w[i, j])).astype(
            "f"
        )
        return cls(j, a, b, fake, x, FEES[rule.start])

    @property
    def available(self):
        return self.a <= self.threshold

    def observe(self, reader, endpoint, use):
        """Only issue the proposal on authorized rows. Others must go to paid search."""
        require(
            use.shape == self.available.shape
            and use.dtype == bool
            and not (use & ~self.available).any(),
            "Scheduled observation outside allowed set",
        )
        i = np.flatnonzero(use)
        score = np.full_like(self.a, np.nextafter(self.threshold, np.inf))
        if len(i):
            j = self.j[i]
            new = endpoint(i, j)
            x = reader.context.inputs(i, j, new)
            require(
                np.array_equal(x[:, VISIBLE], self.placeholder[i][:, VISIBLE]),
                "A visible observation depends on the hidden quotation",
            )
            p = reader.forecasts["equilibrium"].predict(x, "hybrid")
            score[i] = self.a[i] + self.b[i] * p
        require(np.array_equal(endpoint.rank >= 0, use), "Wrong quote charges")
        return score


class Continuation(Reader):
    def __init__(self, base, policy, rank, risk):
        super().__init__(base.x, base.scores)
        self.pointer = rank
        self.policy = policy
        self.risk = risk

    def start(self, w, reason):
        require(reason == "shortfall" and self.risk.shape == (self.n,), "Unknown gate")
        return self.risk

    def execute(self, raw, endpoint):
        request = Access(raw)
        result = self.run(self.policy, request)
        request.match(result.act)
        endpoint.audit(self.pointer, result.act.mask, result.code)
        return result


def hindsight(stop, depth, price):
    """Least cost among decisions allowed to issue a proposal or buy directly."""
    require(
        depth.shape == stop.shape
        and depth.dtype.kind in "iu"
        and (depth >= 1).all()
        and (depth <= 8).all()
        and stop.dtype == bool
        and np.isfinite(price)
        and price >= 0,
        "Expected mandatory positive read counts",
    )
    return np.where(stop & (price < depth), price, depth)
