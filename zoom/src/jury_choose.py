"""Replay each sequence as it arrives. No grades, support labels or future evidence."""

import numpy as np

from .jury import changes, choose, potential, project

PROJECTED = ("single", "pair", "difference")
INERTIA = (5, 10, 20)
DIRECT = ("first", "first_known", "last_known", "latest", "consensus")
METHODS = (
    *DIRECT,
    *PROJECTED,
    "clipped",
    *["project_" + k for k in PROJECTED],
    *["keep_" + str(k) for k in INERTIA],
)


def matrices(empty, single, ii, jj, aux, pair, change):
    """Populate only existing ordered pairs. Missing edges are poisoned."""
    n, m = empty.shape
    out = {k: np.full((n, m, m), np.nan) for k in ("pair", "bounds", "sim", "change")}
    i = np.arange(m)
    for k in out:
        out[k][:, i, i] = 0
    out["sim"][:, i, i] = (~empty).astype(float)
    out["sim"][:, ii, jj] = out["sim"][:, jj, ii] = aux[:, :, 0]
    out["bounds"][:, ii, jj] = aux[:, :, 1]
    out["bounds"][:, jj, ii] = aux[:, :, 2]
    out["pair"][:, ii, jj] = pair[:, :, 0]
    out["pair"][:, jj, ii] = pair[:, :, 1]
    out["change"][:, ii, jj] = change
    out["change"][:, jj, ii] = -change
    out["single"] = single
    out["empty"] = empty
    return out


def evaluate(raw, order):
    """Construct arrays local to every prefix. All missing comparisons remain errors."""
    n, m = raw["empty"].shape
    order = np.asarray(order)
    r, k = order.shape
    if not len(order) or k not in (2, 3, 4) or np.any((order < 0) | (order >= m)):
        raise ValueError("Check sequence lengths")
    d = {}
    for name, value in raw.items():
        d[name] = (
            value[:, order] if value.ndim == 2 else value[:, order[:, :, None], order[:, None, :]]
        )
        if not np.all(np.isfinite(d[name])):
            raise ValueError("Unobserved pair")
    predictions = {
        "single": np.where(d["empty"], 0, np.clip(d["single"], 0, 1)),
        "pair": np.where(d["empty"], 0, np.clip(d["pair"].sum(axis=3) / (k - 1), 0, 1)),
        "difference": potential(d["change"]),
        "clipped": potential(np.clip(d["change"], -d["bounds"], d["bounds"].swapaxes(-1, -2))),
    }
    diagnostics = {}
    for method in PROJECTED:
        x = predictions[method]
        y, gap = project(x, d["bounds"])
        diagnostics[method] = dict(
            gap=gap,
            moved=np.max(np.abs(y - x), axis=-1),
            violation=np.maximum(0, -changes(x) - d["bounds"]).max(axis=(-1, -2)),
            residual=np.maximum(0, -changes(y) - d["bounds"]).max(axis=(-1, -2)),
            changed=(choose(x) != choose(y)).astype(float),
        )
        predictions["project_" + method] = y
    return d["sim"].mean(axis=-1), predictions, diagnostics, d["change"]


def run(raw, known, orders):
    """Prefix positions determine decisions. Only then translate into local reply IDs."""
    n = known.shape[0]
    orders = np.asarray(orders, int)
    r, k = orders.shape
    if any(len(set(row)) != k for row in orders):
        raise ValueError("Duplicate observation")
    series = {m: np.zeros((n, r, k), int) for m in METHODS}
    details = {}
    for t in range(1, k):
        current = orders[:, : t + 1]
        sim, preds, stats, field = evaluate(raw, current)
        details[t] = (preds, stats, field)
        available = known[:, current]
        series["latest"][:, :, t] = t
        series["first_known"][:, :, t] = np.where(
            available.any(axis=-1), available.argmax(axis=-1), t
        )
        series["last_known"][:, :, t] = np.where(
            available.any(axis=-1), t - available[..., ::-1].argmax(axis=-1), 0
        )
        series["consensus"][:, :, t] = choose(sim)
        for name, value in preds.items():
            series[name][:, :, t] = choose(value)
        for cost in INERTIA:
            a = series["keep_" + str(cost)]
            a[:, :, t] = choose(preds["project_difference"], a[:, :, t - 1], cost / 100)
    selected = {}
    for name, x in series.items():
        if np.any((x < 0) | (x > np.arange(k))):
            raise ArithmeticError("Chosen a future response")
        selected[name] = np.take_along_axis(orders[None, :, :], x, axis=-1)
    return selected, details
