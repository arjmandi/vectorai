"""Two waves. Predict a useful crop, then buy any set of remaining full replies.

The controller receives features, actual wrapped lengths and only the replies
paid for so far. The answer key is used by a separate scoring program.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .allowance import choose
from .opportunity import WIDTHS, fees, information
from .rank_forecast import opening

OPEN = ("tuple", "local", "answer")
TARGETS = ("need", "path", "without", "source", "repair")
SCALE = 2**18
ATTENTION = (0, 1, 3, 7, 15, 31)


@dataclass(frozen=True)
class Recipe:
    start: str
    task: str
    solver: str
    premium: int
    cap: int
    z: float = 1.5
    u: float = 0.0
    adjust: float = 0.0

    @property
    def name(self):
        return f"{self.start}_{self.task}_{self.solver}_{self.premium}_{self.cap}_{self.z:g}_{self.u:g}_{self.adjust:g}"


def stack(parts):
    return np.ascontiguousarray(np.column_stack(parts), dtype="f")


def predict(tree, x):
    return expit(tree.predict(x, prediction_type="RawFormulaVal", thread_count=2))


def norm(raw):
    return raw[..., 2] - 0.5 * raw[..., 3]


class Context:
    def __init__(self, a):
        self.a = a
        self.n, self.m = a["prior"].shape
        if self.m != 8 or not self.n:
            raise ValueError("This reader expects eight locations per request")
        self.r = r = np.arange(self.n)
        self.order = order = opening(a)
        self.first = j = order[:, 0]
        self.features, _ = information(a, 8)
        self.costs = costs = fees(a["lengths"], a["question"])
        self.front = np.column_stack([np.zeros(self.n, int), costs[r, j]]).astype("i")
        self.full = costs[:, :, -1]
        self.raw_priority = a["prior"] + 2 * a["head"][:, :, 2]
        self.rank = np.argsort(order, axis=1)
        self.stress = (self.rank >= 3).astype(int) + (np.arange(self.m)[None, :] >= 3)
        self.lead_length = a["lengths"][r, j]
        self.base = stack(
            [
                self.features[r, j],
                self.features[r, order[:, 1]],
                j,
                a["lengths"][r, j],
                a["question"],
                self.front[:, -1],
                np.take_along_axis(self.raw_priority, order, 1),
            ]
        )

    def literal(self, width):
        """Use the full action if the requested crop already covers the whole source."""
        w = np.asarray(width)
        if w.shape != (self.n,) or w.dtype.kind not in "iu" or w.min() < 0 or w.max() > 4:
            raise ValueError("Check opening widths")
        full = self.lead_length <= np.array([0, *WIDTHS])[w]
        return np.where(full & (w > 0), 4, w).astype("i")

    def options(self, w):
        count = self.front[self.r, w]
        part = count / self.front[:, -1]
        return stack([w, count, part, w == 0, w == 4])

    def open_features(self, width):
        return stack([self.base, self.options(width)])

    def bids(self, tree):
        width = [self.literal(np.full(self.n, k, "i")) for k in range(5)]
        x = np.concatenate([self.open_features(w) for w in width])
        return predict(tree, x).reshape(5, self.n).T

    def start(self, recipe, cap, blocks, bids=None):
        """Choose the first observations before invoking the reader."""
        if recipe.startswith("fixed"):
            j = int(recipe[5:])
            if not 0 <= j <= 4:
                raise ValueError("Check fixed width")
            out = np.full(self.n, j, "i")
            for g in blocks:
                while self.front[g, out[g]].sum() > cap * len(g):
                    out[g] -= 1
        else:
            leg, budget = recipe.split("-")
            if leg not in OPEN or bids is None or bids.shape != self.front.shape:
                raise ValueError("Missing or invalid opening bids")
            budget = min(cap, int(budget))
            value = np.rint(SCALE * bids).astype("i")
            out = np.zeros(self.n, "i")
            for g in blocks:
                out[g] = choose(value[g], self.front[g], len(g) * budget).actions
        return self.literal(out)

    def inputs(self, width, reply=None):
        a = self.a
        i = np.repeat(self.r, self.m)
        j = np.tile(np.arange(self.m), self.n)
        lead = self.first[i]
        p, q = a["prior"], self.raw_priority
        extra = [
            self.features[i, j],
            self.base[i],
            self.options(width)[i],
            lead == j,
            p[i, j] - p[i, lead],
            q[i, j] - q[i, lead],
            a["initial"][i, j] == a["initial"][i, lead],
            a["last"][i, j] == a["last"][i, lead],
            self.rank[i, j],
            self.full[i, j],
        ]
        if reply is not None:
            if reply.shape != (self.n, 5) or not np.isfinite(reply).all():
                raise ValueError("Invalid visible replies")
            lo, hi, peak, null, gap = reply.T
            h = self.first
            y, z = a["starts"][self.r, h], a["ends"][self.r, h]
            overlap = np.maximum(0, np.minimum(z, hi) - np.maximum(y, lo))
            v = stack(
                [
                    peak,
                    null,
                    gap,
                    norm(reply),
                    hi - lo,
                    lo == y,
                    hi == z,
                    overlap / np.maximum(z - y, hi - lo),
                ]
            )
            extra.extend([v[i], p[i, lead] + 1.5 * norm(reply)[i] - p[i, j]])
        return stack(extra)

    def odds(self, task, width, reply, tree=None):
        if task == "gap":
            leader = self.a["prior"][self.r, self.first] + 1.5 * norm(reply)
            leader = np.where(width, leader, self.raw_priority[self.r, self.first])
            return expit(self.raw_priority - 0.5 * leader[:, None])
        if task not in TARGETS or tree is None:
            raise ValueError("Missing bid model")
        return predict(tree, self.inputs(width, None if task == "without" else reply)).reshape(
            self.n, self.m
        )

    def buy(self, width, value, cap, premium, blocks, solver):
        if (
            value.shape != self.full.shape
            or not np.isfinite(value).all()
            or value.min() < 0
            or value.max() > 1
            or premium not in ATTENTION
            or solver not in ("core", "once", "direct", "round", "bare")
        ):
            raise ValueError("Check payment rule")
        votes = np.rint(SCALE * value * (1 + premium * self.stress)).astype("i")
        votes[self.r, self.first] *= (width < 4) & (solver != "once")
        debit = self.front[self.r, width]
        active = np.zeros_like(votes, dtype=bool)
        for g in blocks:
            available = int(cap * len(g) - debit[g].sum())
            if available < 0:
                raise ArithmeticError("Opening exceeds cap")
            if not available:
                continue
            v = votes[g].ravel()
            ids = np.flatnonzero(v)
            if not len(ids):
                continue
            price = self.full[g].ravel()[ids]
            if solver in ("direct", "bare"):
                rank = v[ids] if solver == "bare" else v[ids] / price
                order = np.argsort(-rank, kind="stable")
                amounts = np.cumsum(price[order])
                count = int(np.searchsorted(amounts, available, side="right"))
                chosen = list(order[:count])
                if count:
                    available -= int(amounts[count - 1])
                for i in order[count:]:
                    if available < 3:
                        break
                    if price[i] <= available:
                        chosen.append(i)
                        available -= int(price[i])
                selected = ids[chosen]
            else:
                mode = "round" if solver == "round" else "core"
                zeros = np.zeros_like(ids, dtype="i")
                selected = ids[
                    choose(
                        np.stack([zeros, v[ids]], 1), np.stack([zeros, price], 1), available, mode
                    ).actions.astype(bool)
                ]
            i, j = np.divmod(selected, self.m)
            active[g[i], j] = True
            if (self.full[g] * active[g]).sum() + debit[g].sum() > cap * len(g):
                raise ArithmeticError("Purchase exceeds cap")
        return active

    def choose(self, width, reply, mask, paid, rules):
        """Compute the final paid winner. The previous crop is replaced on a repeat."""
        if mask.shape != self.full.shape or paid.shape != (*mask.shape, 5):
            raise ValueError("Check paid observations")
        cols, idx = self.first, self.r
        if (mask[idx, cols] & (width == 4)).any():
            raise ValueError("Duplicate full charge")
        seen = mask.copy()
        seen[idx, cols] |= width > 0
        value = norm(paid)
        first = ~mask[idx, cols]
        value[idx[first], cols[first]] = norm(reply)[first]
        if not np.isfinite(value[seen]).all():
            raise ValueError("No visible reply")
        loc = self.a["head"][:, :, 2]
        for z, u, adjust in rules:
            score = self.a["prior"] + z * value + u * loc
            score[idx, cols] += adjust * (width < 4) * first
            pos = np.where(seen, score, -np.inf).argmax(1)
            pos[~seen.any(1)] = cols[~seen.any(1)]
            action = np.where(mask[idx, pos], 4, width)
            yield pos, action


def begin(c, width, read):
    """The provisional answer has positions but no cross-encoder logits."""
    a, idx, j = c.a, c.r, c.first
    obs = np.zeros((c.n, 5), "f")
    obs[:, 0] = a["starts"][idx, j]
    obs[:, 1] = a["ends"][idx, j]
    active = width > 0
    if active.any():
        i, h = idx[active], j[active]
        y = read(i, h, width[i])
        if y.shape != (len(i), 5) or not np.isfinite(y).all() or np.any(y[:, 0] >= y[:, 1]):
            raise ValueError("Invalid first response")
        obs[i] = y
    return obs
