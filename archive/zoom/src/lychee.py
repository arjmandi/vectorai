"""Choose an opening from unpaid evidence. Rebid for every later passage."""

from itertools import product

import numpy as np

from .data import CACHE
from .guten import check
from .mango import DECODERS, MODES
from .overtake import BONUS, strength
from .overtake_grid import Paths
from .papaya import ARMS
from .papaya_order import ORDER, READER, prob, risk
from .quince import NAMES
from .sumac_data import table
from .tilt import weights
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "lychee"
TEXT = ("product", "average", "robust")
BIDS = ("plain", "worst", "first", "package", "blend")
OPEN = tuple(product(MODES, TEXT, BIDS))
SCALE = (0.25, 0.5, 1.0, 2.0, 4.0)
DECAY = (0.0, 0.25, 0.5, 1.0)
LIMITS = (32, 40, 48, 52, 55, 56, 64)
PRIMARY = ("solve", "product", "package")
PROFILE = (OPEN.index(PRIMARY), READER, 1.0, 0.25)
SIZE = len(OPEN) * len(ARMS) * len(SCALE) * len(DECAY)
FLOOR = 1e-12


def opportunity(p, j, u, w):
    v = p * w
    value = v[np.arange(len(j)), j] * u
    ordered = np.sort(v, axis=1)[:, ::-1]
    marginal = (ordered.cumsum(1) - value[:, None]) / np.arange(1, 9)
    check((marginal >= -1e-12).all())
    return np.stack((marginal[:, 0], marginal.max(1)))


def openings(d, q, earlier):
    sources = prob(q["source"])
    rich, weak, p = (sources[NAMES.index(k)] for k in ("gather_field", "rescue_field", "blend_75"))
    j = p.argmax(1)
    check(np.array_equal(earlier["leader"][0], j))
    w = weights(q["opening"], 2, 8)
    base, first, fallback = [], [], []
    for m, tag in product(MODES, TEXT):
        v = d["choices"][MODES.index(m), np.arange(len(j)), j, DECODERS.index(tag)]
        u = v[:, 5:7].min(1)
        plain = risk(p, j, u, np.ones_like(w))
        worst = np.maximum(risk(rich, j, u, w), risk(weak, j, u, w))
        one, group = np.maximum(opportunity(rich, j, u, w), opportunity(weak, j, u, w))
        blend = opportunity(p, j, u, w)[1]
        scores = np.stack([plain, worst, one, group, blend])
        check((scores >= -1e-12).all() and np.isfinite(scores).all())
        for rule, score in zip(BIDS, scores, strict=True):
            old = ORDER.index((m, "blend_75", tag, rule if rule in ("plain", "worst") else "worst"))
            if rule in ("plain", "worst"):
                check(np.array_equal(np.argsort(-score, kind="stable"), earlier["priority"][old]))
            first.append(np.maximum(FLOOR, score))
            base.append((m, tag, rule))
            fallback.append(old)
    check(tuple(base) == OPEN)
    return dict(first=np.stack(first), fallback=np.array(fallback))


def sequential(reader, ask, u, v, t):
    """The callback can answer only the single currently selected cell per request."""
    w = weights(reader.locator, u, v)
    bonus = BONUS[t] * np.log(w)
    price = reader.p * w
    i = np.arange(reader.n)
    previous = np.zeros_like(price)
    score = np.full_like(price, -np.inf)
    path, chosen, offers = [], [], []
    for k in range(8):
        if k:
            price = reader.bids("trade", i, w, previous, None, score, bonus)
        j = price.argmax(1)
        check((previous[i, j] == 0).all())
        path.append(j)
        offers.append(price[i, j])
        packet = ask(i, j)
        check(np.array_equal(packet[:, 6], reader.cost[i, j]))
        score[i, j] = reader.prior[i, j] + 1.5 * strength(packet) + bonus[i, j]
        chosen.append(score.argmax(1))
        if k < 7:
            q = reader.x.after(i, j, packet)
            previous[i, j] = (1 - reader.p[i, j]) * q / (1 - q)
            check((previous[i, j] > 0).all() and np.isfinite(previous).all())
    return tuple(np.stack(x, axis=1) for x in (path, chosen, offers))


def later(reader, raw, earlier):
    paths = [Paths(reader, raw[r]) for r in (0, 1)]
    bids, err = [], []
    for h, (r, u, v, t) in enumerate(ARMS):
        g = paths[r].get("trade", u, v, t)
        order, chosen, b = sequential(reader, lambda i, j, r=r: raw[r, i, j], u, v, t)
        check(np.array_equal(g.order, order) and np.array_equal(g.chosen, chosen))
        check(
            np.array_equal(earlier["order"][h], order) and np.array_equal(earlier["win"][h], chosen)
        )
        gap = np.abs(g.bids - b).max()
        check(gap <= 1e-12 and np.array_equal(g.bids > 0, b > 0))
        bids.append(b[:, 1:])
        err.append(gap)
    return dict(later=np.stack(bids), errors=np.array(err))


def bids(first, later, scale, decay):
    n = len(first)
    check(later.shape == (n, 7) and scale in SCALE and decay in DECAY)
    y = np.column_stack([first, later * (scale * decay ** np.arange(7))])
    depth = np.cumprod(y > 0, axis=1).sum(1)
    check((depth > 0).all() and np.isfinite(y).all())
    return y, depth


def path(stage):
    check(stage in ("pilot", "tune", "check"))
    return HOME / (stage + "-bids.npz")


def reopen(stage):
    check_seals("LYCHEE-" + stage.upper() + "-BIDS")
    f = path(stage)
    check({r["sha"] for r in table("lychee_" + stage + "_bids")} == {digest(f)})
    with np.load(f) as z:
        data = dict(z)
    check(data["first"].shape == (len(OPEN), data["later"].shape[1]))
    check(data["later"].shape[0] == len(ARMS))
    return data
