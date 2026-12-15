"""Causal selection of individual candidate inspections in a pool.

All features before a purchase use first-stage ranks and offered lengths.
Only the chosen candidate's response enters the tree and rank update for it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .review_discount import WIDTH, Forecast, bins, features
from .review_gradient import diagonal, evaluate, opening

SIZES = ("pooled", "conditional")
DEPTHS = ("bayes", "tree", "center08", "center12", "center16", "paid")
FEES = (0.0, 0.5, 1.0, 1.5)
IMMEDIATE = ("spot", "coarse")
INTEGRATED = ("area", "mid", "gauss2", "end")
DIRECT = ("prior", "tree", "uncertain", "near", "original", "random", "unit")
UPDATE = ("spot", "prior", "unmoved")


def rank_data(positions, fee):
    x = features(positions)
    if fee.shape != x[:, :-1].shape[:2] or np.any(fee <= 0) or not np.isfinite(fee).all():
        raise ValueError("Check passage prices")
    v = np.log(fee / 160.0)
    peak = (positions == 1).mean(-1)
    agree = (positions <= 4).mean(-1)
    other = np.stack(
        [
            v,
            v - v.mean(axis=1, keepdims=True),
            np.abs(v),
            fee < 64,
            fee >= 384,
            peak * agree,
            agree * agree,
            peak * v,
            agree * v,
        ],
        -1,
    )
    return np.concatenate([x, np.pad(other, ((0, 0), (0, 1), (0, 0)))], axis=-1)


def strata(fee):
    return 2 * (np.arange(fee.shape[1]) >= 4) + (fee >= 160).astype(int)


def train_laws(x, fee, target, score):
    simple = Forecast.fit(x, target, score)
    groups = strata(fee)
    coded = bins(score, 16)
    prior = np.broadcast_to(simple.off, (5, 16)).copy()
    new = np.broadcast_to(simple.on, (5, 16)).copy()
    for i in range(4):
        sel = groups == i
        for array, w, z in [
            (prior, target.sum(-1, keepdims=True) - target[:, :-1], 512),
            (new, target[:, :-1], 64),
        ]:
            counts = np.bincount(coded[sel], weights=w[sel], minlength=16)
            array[i + 1] = (counts + z * array[0]) / (counts.sum() + z)
    return simple.beta, prior, new


def train_tree(x, y):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier(
        iterations=96,
        depth=5,
        learning_rate=0.08,
        l2_leaf_reg=6,
        random_seed=73,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        loss_function="Logloss",
    )
    model.fit(np.ascontiguousarray(x.reshape(-1, x.shape[-1]), "f"), y.ravel().astype("i"))
    return model


def predict_tree(net, x):
    a = net.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=2)
    return a.reshape(x.shape[:-1])


@dataclass
class Access:
    beta: np.ndarray
    off: np.ndarray
    on: np.ndarray
    cheap: object
    rich: object

    @classmethod
    def fit(cls, pos, price, target, y, score):
        x = rank_data(pos, price)
        a = x[:, :-1]
        z = np.concatenate((a, score[..., None]), axis=-1)
        return cls(*train_laws(x, price, target, score), train_tree(a, y), train_tree(z, y))

    def stage(self, ids, positions, price):
        x = rank_data(positions, price)
        p = softmax(x @ self.beta, axis=-1)
        return Stage(
            ids,
            price,
            p,
            predict_tree(self.cheap, x[:, :-1]),
            x[:, :-1],
            self.rich,
            self.off,
            self.on,
            strata(price),
        )

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "prior.npz", beta=self.beta, off=self.off, on=self.on)
        self.cheap.save_model(str(folder / "cheap.cbm"))
        self.rich.save_model(str(folder / "rich.cbm"))

    @classmethod
    def load(cls, folder):
        from catboost import CatBoostClassifier

        a, b = CatBoostClassifier(), CatBoostClassifier()
        a.load_model(str(folder / "cheap.cbm"))
        b.load_model(str(folder / "rich.cbm"))
        with np.load(folder / "prior.npz") as f:
            return cls(f["beta"], f["off"], f["on"], a, b)


def pack(a, k):
    return a.reshape(*a.shape[:-1], k, 16 // k).sum(-1)


@dataclass
class Stage:
    ids: np.ndarray
    fee: np.ndarray
    p: np.ndarray
    tree: np.ndarray
    x: np.ndarray
    rich: object
    off: np.ndarray
    on: np.ndarray
    group: np.ndarray

    def law(self, key, levels=16):
        if key == "pooled":
            return pack(self.off[0], levels), pack(self.on[0], levels)
        if key == "conditional":
            return pack(self.off, levels)[self.group + 1], pack(self.on, levels)[self.group + 1]
        raise ValueError("Unknown observation model")

    def subset(self, sl):
        return Stage(
            self.ids[sl],
            self.fee[sl],
            self.p[sl],
            self.tree[sl],
            self.x[sl],
            self.rich,
            self.off,
            self.on,
            self.group[sl],
        )

    def revised(self, score, paid, key, levels=16):
        prior = self.p.copy()
        prior[:, :-1] *= np.exp(self.log_evidence(score, paid, key, levels))
        return prior / prior.sum(1, keepdims=True)

    def log_evidence(self, score, paid, key, levels=16):
        if score.shape != paid.shape or paid.shape != self.fee.shape or paid.dtype.kind != "b":
            raise ValueError("Observation mask required")
        g = self.group[paid] + 1 if key == "conditional" else 0
        category = bins(score[paid], levels)
        w = pack(self.on, levels)[g, category] / pack(self.off, levels)[g, category]
        log = np.zeros_like(self.fee, dtype=float)
        log[paid] = np.log(w)
        return log

    def rescore(self, score, paid, key, method):
        if method == "tree":
            out = self.tree.copy()
            if paid.any():
                z = np.column_stack((self.x[paid], score[paid]))
                out[paid] = predict_tree(self.rich, z)
            return out
        if method == "paid":
            # Use two keys directly in the sorter for paid first. This column only
            # orders within paid/unpaid blocks.
            v = np.zeros_like(self.fee, dtype=float) - np.arange(WIDTH)
            v[paid] = score[paid]
            return v
        v = np.log(self.p[:, :-1])
        if method == "bayes":
            return v + self.log_evidence(score, paid, key)
        if method in ("center08", "center12", "center16"):
            v[paid] += int(method[6:]) * 0.1 * (score[paid] - 6.5)
            return v
        raise ValueError("Missing readout")

    def order(self, score, paid, key, method):
        u = self.rescore(score, paid, key, method)
        return sorting(self.ids, u, paid, method)

    def bids(self, method, key, seen=None, observed=None):
        """Only a point derivative with newly observed competitors is needed in later waves."""
        if seen is None:
            current = self.p
        else:
            if method not in UPDATE:
                raise ValueError("No online update for this rule")
            current = self.p if method == "unmoved" else self.revised(observed, seen, key)
        p = current[:, :-1]
        if method == "tree":
            return 1 / (1 + np.exp(-self.tree))
        if method == "prior":
            return p.copy()
        if method == "uncertain":
            return p * (1 - p)
        if method == "near":
            cutoff = np.sort(p, axis=1)[:, -10]
            return 1 / (1 + np.abs(np.log(p / cutoff[:, None])))
        if method == "unit":
            return np.ones_like(p)
        if method == "original":
            return np.broadcast_to(1 / (np.arange(WIDTH) + 1.0), p.shape)
        if method == "random":
            # Deterministic per row and candidate identifiers. No past judgments.
            z = self.ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
            z ^= z[:, :1] >> np.uint64(14)
            z = (z ^ (z >> np.uint64(31))) * np.uint64(0xBF58476D1CE4E5B9)
            return z.astype("d") / 2.0**64
        a, b = self.law(key, 4 if method == "coarse" else 16)
        if method in (*IMMEDIATE, "unmoved"):
            return opening(current, a, b)
        if method in ("mid", "end"):
            return np.maximum(
                evaluate(current, a, b, np.full((1, WIDTH), 0.5 if method == "mid" else 1.0))[1][
                    :, 0
                ],
                0.0,
            )
        if method in ("area", "gauss2"):
            return np.maximum(diagonal(current, a, b, None if method == "area" else 2), 0.0)
        raise ValueError("Missing buyer")


def sorting(ids, u, paid, method):
    if method == "paid":
        return np.lexsort((ids, -u, ~paid), axis=-1)
    return np.lexsort((ids, -u), axis=-1)


def blocks(n):
    for i in range(0, n, 50):
        yield slice(i, min(n, i + 50))


def invoice(fee, ratio):
    if ratio not in (0.25, 0.5, 0.75, 1.0):
        raise ValueError("Unknown price")
    return np.array([int(fee[s, :16].sum() * ratio) for s in blocks(len(fee))], np.int64)


def choose(value, price, seen, ratio, power, step=1, rounds=1):
    if (
        value.shape != price.shape
        or price.shape != seen.shape
        or not np.isfinite(value).all()
        or price.dtype.kind not in "iu"
        or np.any(price <= 0)
        or seen.dtype.kind != "b"
        or power not in FEES
        or not 1 <= step <= rounds
        or rounds not in (1, 2, 4)
    ):
        raise ValueError("Invalid bid, queue or tariff")
    budget = invoice(price, ratio) * step // rounds
    new = np.zeros(seen.shape, bool)
    bill = price * seen
    raw = np.where(seen, -np.inf, value / (price**power))
    for k, s in enumerate(blocks(len(price))):
        available = int(budget[k] - bill[s].sum())
        if available < 0:
            raise ValueError("Existing purchases exceed capacity")
        bids = raw[s].ravel()
        order = np.argsort(-bids, kind="stable")
        order = order[: int((~seen[s]).sum())]
        cost = price[s].ravel()[order]
        prefix = np.cumsum(cost)
        end = int(np.searchsorted(prefix, available, side="right"))
        out = new[s].reshape(-1)
        out[order[:end]] = True
        if end < len(cost):
            spare = available - int(prefix[end - 1] if end else 0)
            for i in np.flatnonzero(cost[end:] <= spare) + end:
                if cost[i] <= spare:
                    out[order[i]] = True
                    spare -= cost[i]
                    if not spare:
                        break
    if np.any(new & seen):
        raise ArithmeticError("Double charge")
    return new


@dataclass(frozen=True)
class Policy:
    name: str
    law: str
    power: float
    waves: int
    readout: str

    def encode(self):
        return f"{self.name}:{self.law}:{self.power:g}:{self.waves}:{self.readout}"

    @classmethod
    def parse(cls, key):
        name, law, power, waves, rule = key.split(":")
        return cls(name, law, float(power), int(waves), rule)


def buy(stage, policy, ratio, serve, first=None):
    seen = np.zeros_like(stage.ids, bool)
    scores = np.full(seen.shape, np.nan)
    work = []
    for i in range(policy.waves):
        if i == 0:
            rate = first if first is not None else stage.bids(policy.name, policy.law)
        else:
            rate = stage.bids(policy.name, policy.law, seen, scores)
        new = choose(rate, stage.fee, seen, ratio, policy.power, i + 1, policy.waves)
        scores[new] = serve(new)
        if not np.isfinite(scores[new]).all():
            raise ValueError("Missing response")
        seen |= new
        work.append(int(new.sum()))
    return seen, scores, work
