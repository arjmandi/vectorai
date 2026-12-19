"""Conservative comparison orders. The estimator has no purchased replies."""

import numpy as np

from . import gather, nearby, rescue
from .data import CACHE
from .guten import check
from .overtake import BONUS, PREMIUMS
from .rank_forecast import opening
from .sumac_data import table
from .tilt import weights
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "quince"
MIX = (0.25, 0.5, 0.75)
NAMES = (
    *(f"nearby_{t}" for t in nearby.VIEWS),
    *(f"gather_{t}" for t in gather.VIEWS),
    *(f"rescue_{t}" for t in rescue.VIEWS),
    *(f"blend_{int(100 * t)}" for t in MIX),
)
PROFILES = tuple((name, u, v) for name in NAMES for u, v in PREMIUMS)


def sources(state):
    from . import gather_model, nearby_model, rescue_model

    y = state.prior
    b = state.work.bank
    streams = nearby.Streams(b.word, b.qp, b.token, b.dp, state.ids).verify(y, state.span)
    check(np.array_equal(streams.features(y, "bag"), state.bag))
    base = nearby.design(y, state.bag)
    out = {}
    for view in nearby.VIEWS:
        obj = nearby_model.Models(view, ("source",)).observe(y, streams)
        out["nearby_" + view] = obj.values["source"]
    for view in gather.VIEWS:
        obj = gather_model.Models(view).observe(y, streams, state.features, base)
        out["gather_" + view] = obj.values["source"]
    for view in rescue.VIEWS:
        obj = rescue_model.Models(view).observe(y, state.bag, state.features)
        out["rescue_" + view] = obj.source
    for v in MIX:
        out["blend_" + str(int(100 * v))] = rescue.flow(out["rescue_field"], out["gather_field"], v)
    check(tuple(out) == NAMES)
    return np.stack(list(out.values()))


def inventory(y, source):
    top = opening(y)
    check(source.shape == (len(NAMES), len(top), 8))
    check((source > 0).all() and (source < 1).all())
    w = np.stack([weights(top, u, v) for u, v in PREMIUMS])
    p = source / np.maximum(1.0, source.sum(-1, keepdims=True))
    order = np.argsort(-(p[:, None] * w[None]), axis=-1, kind="stable").reshape(-1, len(top), 8)
    return dict(
        names=np.array(NAMES), source=source, order=order.astype("u1"), premium=w, opening=top
    )


def path(stage):
    check(stage in ("tune", "check", "pilot"))
    return HOME / (stage + "-orders.npz")


def reopen(stage):
    check_seals("QUINCE-" + stage.upper() + "-ORDERS")
    log = table("quince_" + stage + "_orders")
    f = path(stage)
    check({r["sha"] for r in log} == {digest(f)})
    with np.load(f) as z:
        a = dict(z)
    check(tuple(a["names"]) == NAMES and len(a["order"]) == len(PROFILES))
    check(np.all(np.sort(a["order"], axis=-1) == np.arange(8)))
    return a


def closing(prior, raw, premium):
    check(raw.shape == (*prior.shape, 7) and np.isfinite(raw).all())
    y = prior.astype("d") + 1.5 * (raw[..., 2].astype("d") - 0.5 * raw[..., 3].astype("d"))
    return y[None] + np.log(premium)[None] * np.asarray(BONUS)[:, None, None]


def winners(order, value):
    """Update using only the purchased rank at this step. Tie by lower search rank."""
    n = len(order)
    check(value.shape == (len(BONUS), n, 8) and np.all(np.sort(order, axis=-1) == np.arange(8)))
    high = np.full((len(BONUS), n), -np.inf)
    win = np.full_like(high, 8, dtype="u1")
    out = []
    for j in order.T:
        x = value[:, np.arange(n), j]
        win = np.where((x > high) | ((x == high) & (j < win)), j, win)
        high = np.maximum(high, x)
        out.append(win)
    return np.stack(out, axis=-1)


def independent(order, value, win):
    """Independent clamp to the legal set for each prefix."""
    ranks = np.argsort(order, axis=-1)
    for k in range(8):
        vote = np.where(ranks[None] <= k, value, -np.inf).argmax(-1)
        check(np.array_equal(vote, win[..., k]))
