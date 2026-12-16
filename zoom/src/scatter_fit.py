"""A candidate's response distribution and its two calibrated interpretations."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, logsumexp

from .influence_features import unary
from .race_review import NAMES
from .role_grade import PRIMARY

START = 8
WIDTH = 512
SEED = 3013
FOLDS = (0, 1, 2, 3, -1)
QUANT = np.asarray([0.5, 1.5, 2.5, 3.5, 4.5, 5.25, 6, 6.75, 7.5, 8.5, 10.0, 12.0])
LEVEL = np.asarray([0, 1, 2, 3, 4, 4.875, 5.625, 6.375, 7.125, 8, 9.25, 11, 13.5])
KINDS = ("bins", "continuous")
MODES = ("response", *KINDS)
VARIANTS = (*MODES, "bins_ridge", "continuous_ridge")


def bins(z):
    if not np.isfinite(z).all():
        raise ValueError("Check reply")
    return np.searchsorted(QUANT, z, side="right")


def initial(logits):
    if (
        logits.ndim != 2
        or not len(logits)
        or logits.shape[1] != WIDTH
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Check logits")
    pos = np.argsort(-logits, axis=1, kind="stable")[:, :START]
    paid = np.zeros_like(logits, bool)
    paid[np.arange(len(pos))[:, None], pos] = True
    return paid


def cheap(data, price, used, answers):
    """Only these eight replies may contribute to fixed predictors of other sites."""
    s = data[PRIMARY]
    if (
        s.shape != price.shape
        or price.dtype.kind not in "ui"
        or price.min() < 3
        or price.max() > 384
        or not np.array_equal(used, initial(s))
        or used.dtype != bool
        or answers.shape != (len(s) * START,)
        or not np.isfinite(answers).all()
    ):
        raise ValueError("Eight observations and valid prices required")
    core = unary(s, data["words"], data["ids"], data["role_faces"])
    # Row-major mask order, independent of how the eight were requested.
    a = s[used].reshape(len(s), START).astype("d")
    y = answers.reshape(a.shape).astype("d")
    strongest = np.take_along_axis(y, a.argmax(1)[:, None], axis=1).ravel()
    info = np.stack(
        [
            y.max(1),
            np.partition(y, -2, axis=1)[:, -2],
            y.min(1),
            y.mean(1),
            y.std(1),
            logsumexp(y, axis=1),
            strongest,
            a.min(1),
            a.mean(1),
            a.std(1),
            ((a - a.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean(1),
            (y >= 7.0).mean(1),
            (y <= 2.0).mean(1),
        ],
        axis=1,
    )
    aux = np.stack([np.log(price), price == 384, np.log(price / data["words"]), used], axis=-1)
    return np.concatenate(
        (core, np.broadcast_to(info[:, None, :], (*s.shape, info.shape[1])), aux),
        axis=-1,
    ).astype("f")


def reports(features, z):
    """Local interaction features for the probability of a marked address."""
    if features.ndim != 2 or features.shape[1] != 34 or not len(features):
        raise ValueError("Invalid feature panel")
    s, u, high, mean, scale, lse = features[:, [0, 5, 17, 20, 21, 22]].T.astype("d")
    z = np.broadcast_to(np.asarray(z, "d"), s.shape)
    extra = np.column_stack(
        [
            z,
            z - high,
            z - mean,
            (z - mean) / (scale + 0.3),
            z - lse,
            s * z,
            u * z,
            z * z,
            np.maximum(z - 4.0, 0),
            np.maximum(z - 7.0, 0),
            np.maximum(2.0 - z, 0),
        ]
    )
    out = np.column_stack((features, extra)).astype("f")
    if not np.isfinite(out).all():
        raise ValueError("Invalid observation")
    return out


def correction(reader, x, z, rule):
    if rule not in NAMES:
        raise ValueError("Unknown estimator")
    y = reader.change(reports(x, z), rule)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ArithmeticError("Invalid posterior")
    return y


def probabilities(model, cheap_data):
    x = cheap_data.reshape(-1, cheap_data.shape[-1])
    out = model.predict(x, prediction_type="Probability", thread_count=1)
    if (
        out.shape != (len(x), len(LEVEL))
        or (out <= 0).any()
        or not np.allclose(out.sum(axis=-1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ArithmeticError("Check reply probabilities")
    return out.reshape(*cheap_data.shape[:2], len(LEVEL))


def all_points(reader, x, used, answers, rule):
    if used.shape != x.shape[:2] or used.sum() != len(answers) or used.dtype != bool:
        raise ValueError("Invalid observed inputs")
    baseline = correction(reader, x[used], answers, rule)
    core = x[~used]
    result = np.empty((*used.shape, len(LEVEL)))
    result[used] = baseline[:, None]
    result[~used] = np.column_stack([correction(reader, core, t, rule) for t in LEVEL])
    return result


def estimate(s, delta, gain):
    if s.shape != delta.shape or gain not in (0.5, 0.75, 1.0):
        raise ValueError("Invalid interpretation")
    y = s + gain * delta
    if not np.isfinite(y).all():
        raise ValueError("Invalid corrected logits")
    return np.clip(y, -24.0, 24.0)


@dataclass
class Distribution:
    """Fixed independent forecasts and posterior supports before the optional reviews."""

    rho: np.ndarray
    paid: np.ndarray
    mean: np.ndarray

    @classmethod
    def from_scores(cls, s, rho, delta, gain):
        if (
            rho.ndim != 3
            or rho.shape != delta.shape
            or rho.shape[:2] != s.shape
            or rho.shape[-1] != len(LEVEL)
            or rho.min() < 0
            or not np.allclose(rho.sum(2), 1.0, rtol=0, atol=1e-10)
        ):
            raise ValueError("Invalid forecast")
        values = expit(estimate(np.broadcast_to(s[:, :, None], delta.shape), delta, gain))
        mean = (rho * values).sum(2)
        if not ((mean > 0) & (mean < 1)).all():
            raise ArithmeticError("Degenerate forecast")
        return cls(rho, values, mean)

    def revise(self, reviewed, observations):
        if (
            reviewed.dtype != bool
            or reviewed.shape != self.mean.shape
            or observations.shape != (int(reviewed.sum()),)
        ):
            raise ValueError("Wrong number of reviews")
        actual = self.mean.copy()
        i, j = np.nonzero(reviewed)
        actual[i, j] = self.paid[i, j, bins(observations)]
        return actual

    def logits(self, reviewed, observations):
        return logit(self.revise(reviewed, observations))


class Ledger:
    """Only pay(mask) supplies evidence. Repeated purchases are errors."""

    __slots__ = ("__hidden", "__opened", "__values", "__calls")

    def __init__(self, hidden):
        if hidden.ndim != 2 or hidden.shape[1] != WIDTH or not len(hidden):
            raise ValueError("Check ledger")
        self.__hidden = hidden
        self.__opened = np.zeros_like(hidden, bool)
        self.__values = np.full(hidden.shape, np.nan, "d")
        self.__calls = []

    def pay(self, mask):
        if (
            self.__opened.shape != mask.shape
            or mask.dtype != bool
            or (self.__opened & mask).any()
            or not mask.any()
        ):
            raise ValueError("Check purchase")
        values = self.__hidden[mask].copy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite paid reply")
        self.__values[mask] = values
        self.__opened |= mask
        self.__calls.append(mask.copy())
        return values

    def record(self):
        return self.__opened.copy(), self.__values[self.__opened]

    @property
    def receipts(self):
        return tuple(v.copy() for v in self.__calls)
