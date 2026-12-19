"""Range-indexed name probabilities with optional single-forecast screening."""

from dataclasses import dataclass

import numpy as np

from .census import Panel
from .native import extension


@dataclass(frozen=True)
class Forecast:
    logits: np.ndarray | None = None
    trust: float = 0.0
    temperature: float = 1.0
    null: float = 1.0

    def __call__(self, z):
        model = Panel(np.empty((0, 2), np.int32), np.empty((0, 4)), z, 0, 0, 0, {})
        return model.mixture(self.logits, self.trust, self.temperature, self.null)


@dataclass
class Fixed(Panel):
    """For this forecast, every display at or above the price floor is preserved."""

    prior: np.ndarray

    def probabilities(self, weights):
        if not np.array_equal(weights, self.prior):
            raise ValueError("Recompile to change a fixed forecast")
        return super().probabilities(weights)


def solve(scores, tokens, minimum=0.1, route="hybrid", forecast=None):
    """Without a forecast, return all conditional columns required by CENSUS."""
    a, b = tokens
    if a.dtype != np.int32 or b.dtype != np.int32:
        raise ValueError("Token ids must be int32")
    saved = []

    def prior(z):
        weight = forecast(z) if isinstance(forecast, Forecast) else forecast
        w = np.array(weight, dtype=np.float64, order="C", copy=True)
        w.setflags(write=False)
        saved.append(w)
        return w

    data = extension("relay").table(
        np.ascontiguousarray(scores, "d"),
        np.ascontiguousarray(a),
        np.ascontiguousarray(b),
        minimum,
        route,
        None if forecast is None else prior,
    )
    items = (
        data.pop("spans"),
        data.pop("conditional"),
        data.pop("logz"),
        minimum,
        data.pop("bound"),
        data.pop("cutoff"),
        data,
    )
    if saved:
        return Fixed(*items, saved[0])
    return Panel(*items)
