"""Priority is computed without replies. Forced-depth rivals can still reorder after paying."""

from dataclasses import replace
from itertools import product

import numpy as np

from .guten import check
from .mango import DECODERS, MODES
from .mango_work import ORIGINS, origins
from .overtake import Reader
from .papaya import ARMS, HOME, canonical, prefixes, price
from .quince import NAMES, PREMIUMS
from .sumac_data import table
from .trail import verify_trace
from .tulip import digest
from .velocity_store import check_seals

SOURCES = ("blend_75", "gather_field", "gather_single")
TEXT = ("maple", "sumac", "product", "average", "robust", "locator")
RULES = ("span", "source", "shortfall", "plain", "premium", "worst", "compact", "tail")
CAPS = (8, 3, 2, 1)
EIGHTHS = (4, 5, 6, 7, 8, 10)
SEED = 910978
ORDER = tuple(product(MODES, SOURCES, TEXT, RULES))
PRIMARY = ("solve", "blend_75", "product", "worst")
PRIORITY = ORDER.index(PRIMARY)
READER = ARMS.index((1, 2, 8, 4))


class FixedReader(Reader):
    def bids(self, *args):
        """Continue for eight. Return a positive bid only on the ordinary highest candidate."""
        old = super().bids(*args)
        best = old.argmax(1)
        check(np.isfinite(old[np.arange(len(best)), best]).all())
        return (np.arange(8) == best[:, None]).astype("d")


def extend(reader, rule, raw, cost, paths):
    box = FixedReader(reader.x, reader.scores)
    out = []
    for j, (r, u, v, b) in enumerate(ARMS):
        p = replace(price(rule, (u, v, b)), step=0)
        a = canonical(box, p, raw[r])
        h = verify_trace(a.act.trace, a.act.mask)
        check((h >= 0).all())
        old = verify_trace(paths["trace"][j], paths["mask"][j])
        used = old >= 0
        check(np.array_equal(h[used], old[used]))
        win, bill = prefixes(
            box.prior, box.locator, (u, v, b), a.act.trace, a.act.mask, raw[r], cost[r]
        )
        check((2 * win[:, -1] + 1 == a.code).all() and (win[used] == paths["win"][j][used]).all())
        check(np.array_equal(bill[used], paths["bill"][j][used]))
        out.append((h.astype("u1"), win, bill))
    trace, winner, fees = map(np.stack, zip(*out, strict=True))
    return dict(order=trace, win=winner, bill=fees)


def risk(p, j, u, w):
    n = len(j)
    check(p.shape == w.shape == (n, 8) and u.shape == (n,))
    check((p >= 0).all() and (p.sum(1) <= 1 + 1e-8).all() and (u >= 0).all() and (u <= 1).all())
    losses = np.ones_like(p, dtype="d")
    losses[np.arange(n), j] = 1.0 - u
    return (w * p * losses).sum(1)


def prob(p):
    return p / np.maximum(1.0, p.sum(-1, keepdims=True))


def orders(d, q, shortfall):
    source = prob(q["source"])
    rich = source[NAMES.index("gather_field")]
    weak = source[NAMES.index("rescue_field")]
    compact = prob(origins(d)[:, ORIGINS.index("average")])
    w = q["premium"][PREMIUMS.index((2, 8))].astype("d")
    n = len(shortfall)
    i = np.arange(n)
    out = []
    profile = []
    origins_rank = []
    for name in SOURCES:
        j = source[NAMES.index(name)].argmax(1)
        origins_rank.append(j)
    for m, name, dec in product(MODES, SOURCES, TEXT):
        j = origins_rank[SOURCES.index(name)]
        p = source[NAMES.index(name)]
        h = MODES.index(m)
        ans = d["choices"][h, i, j, DECODERS.index(dec)]
        u = ans[:, 5:7].min(1)
        worst = np.maximum(risk(rich, j, u, w), risk(weak, j, u, w))
        extra = np.maximum(worst, risk(compact[h], j, u, w))
        penalty = (p * (w - 1) * (np.arange(8) != j[:, None])).sum(1)
        scores = np.stack(
            [
                1 - u,
                1 - p[i, j],
                shortfall,
                risk(p, j, u, np.ones_like(w)),
                risk(p, j, u, w),
                worst,
                extra,
                penalty + p[i, j] * (1 - u),
            ]
        )
        check(scores.shape == (len(RULES), n) and np.isfinite(scores).all())
        order = np.argsort(-scores, axis=1, kind="stable")
        out.extend(order)
        profile.extend((m, name, dec, key) for key in RULES)
    check(tuple(profile) == ORDER and n < 65536)
    return dict(priority=np.stack(out).astype("u2"), leader=np.stack(origins_rank).astype("u1"))


def path(stage):
    check(stage in ("pilot", "tune", "check"))
    return HOME / (stage + "-orders.npz")


def reopen(stage):
    check_seals("PAPAYA-" + stage.upper() + "-ORDERS")
    log = table("papaya_" + stage + "_orders")
    f = path(stage)
    check({r["sha"] for r in log} == {digest(f)})
    with np.load(f) as z:
        a = dict(z)
    s = a["priority"]
    check(len(s) == len(ORDER) and np.all(np.sort(s, axis=1) == np.arange(s.shape[1])))
    check(a["order"].shape == (len(ARMS), s.shape[1], 8))
    return a
