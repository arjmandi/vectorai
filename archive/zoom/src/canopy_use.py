"""Cost-sensitive decisions made only from cheap observations and fitted forecasts."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .beacon import locate, observation
from .beacon_field import BITS, PREFIX, PREMIUM, PRICES, SIZE
from .beacon_panel import result_table
from .beacon_search import CAPPED, RULES, leaders
from .canopy import Law, require
from .rank_forecast import opening

# Separate ordered controls for five available prefixes and all nine prefixes.
FAMILIES = {
    "entropy": "entropy",
    "independent": "independent",
    "common": "common",
    "sum": "sum",
    "none": "none",
    "shared": "entropy",
    "uniform": "entropy",
    "prefix": "entropy",
    "prefix9": "entropy",
    "single": "none",
}
GROUPS = {k: np.flatnonzero(SIZE == k).astype(np.int32) for k in range(9)}
GRID = np.arange(256)


@dataclass(frozen=True)
class Setting:
    family: str
    late: int = 0
    hard: int = 0
    step: int = 0
    full: bool = False

    def checked(self):
        require(
            self.family in FAMILIES
            and type(self.full) is bool
            and type(self.step) is int
            and 0 <= self.step < len(PRICES)
            and all(type(v) is int and v in PREMIUM for v in (self.late, self.hard))
            and (self.family != "uniform" or not (self.late or self.hard))
            and (
                not self.full
                or (self.family != "single" and not self.step and not self.late and not self.hard)
            ),
            "Incorrect setting",
        )
        return self

    def json(self):
        return asdict(self)


def menu(key, prices=PRICES, premiums=PREMIUM):
    require(key in FAMILIES, "Unknown family")
    for a, b in [(0, 0)] if key == "uniform" else product(premiums, repeat=2):
        for price in prices:
            yield Setting(key, a, b, PRICES.index(price)).checked()
    if key != "single":
        yield Setting(key, full=True)


def terms(f, survival, nominee, hard, share):
    """E[source + grounded F1], E[late grounded F1], E[hard grounded F1] at each vertex."""
    n = len(f.source)
    pos = survival[:, 2 if share else 0]
    neg = survival[:, 2 if share else 1]
    good = pos * BITS.T * (f.source * f.paid)[:, :, None]
    bad = neg * BITS.T * (f.source * (1 - f.paid))[:, :, None]
    i = np.arange(n)
    good[i, nominee, 0] = f.source[i, nominee] * f.cheap[i, nominee]
    bad[i, nominee, 0] = f.source[i, nominee] * (1 - f.cheap[i, nominee])
    return (
        2 * good.sum(1) + bad.sum(1),
        good[:, 3:, :].sum(1),
        (good * hard[:, :, None]).sum(1),
    )


def compress(value, family):
    """Best choice at each allowed count, then price only these representatives."""
    n = len(value)
    require(
        family in FAMILIES and value.shape == (n, 256) and np.isfinite(value).all(), "Bad value"
    )
    if family in ("prefix", "prefix9"):
        masks = PREFIX if family == "prefix" else (1 << np.arange(9)) - 1
        return np.broadcast_to(masks, (n, len(masks))), value[:, masks]
    m = 2 if family == "single" else 9
    choices = np.empty((n, m), np.uint8)
    for k in range(m):
        ids = GROUPS[k]
        choices[:, k] = ids[value[:, ids].argmax(1)]
    return choices, np.take_along_axis(value, choices, axis=1)


def resolve(value, family, prices):
    """Resolve ties by fewer purchases and then by the lowest bit mask."""
    masks, best = compress(value, family)
    fee = np.asarray(prices, float)
    require(
        fee.ndim == 1 and len(fee) > 0 and np.isfinite(fee).all() and fee.min() >= 0,
        "Invalid prices",
    )
    utility = best[None, :, :] - fee[:, None, None] * SIZE[masks[0]]
    return masks[np.arange(len(masks)), utility.argmax(2)].astype(np.uint8)


def schedule(settings):
    require(bool(settings), "No settings")
    groups = {}
    fixed = []
    for i, setting in enumerate(settings):
        g = setting.checked()
        if g.full:
            fixed.append(i)
        else:
            key = (g.family, g.late, g.hard)
            groups.setdefault(FAMILIES[g.family], {}).setdefault(key, []).append(i)
    for v in groups.values():
        for key, ids in v.items():
            v[key] = (ids, [PRICES[settings[j].step] for j in ids])
    return groups, fixed


def solve(y, forecast, settings, batch=128, depth=48):
    """Output one unsigned byte per request per setting. No paid observations."""
    o = observation(y)
    n = len(o["question"])
    require(
        type(batch) is int and batch >= 1 and len(forecast.checked().source) == n, "Wrong batch"
    )
    q = locate(o)
    hard = np.argsort(opening(o), axis=1) >= 3
    jobs, fixed = schedule(settings)
    answer = np.full((len(settings), n), 255, np.uint8)
    for start in range(0, n, batch):
        sl = slice(start, start + batch)
        f = forecast.cut(sl)
        law = Law.from_probabilities(f.rival, f.any, depth)
        for kind, task in jobs.items():
            table = law.table(kind)
            cached = {}
            for (key, a, b), (ids, prices) in task.items():
                shared = key == "shared"
                if shared not in cached:
                    cached[shared] = terms(f, table, q[sl], hard[sl], shared)
                value, late, risk = cached[shared]
                answer[ids, sl] = resolve(value + a * late + b * risk, key, prices)
    require(np.all(answer[fixed] == 255), "Wrong exhaustive choice")
    return answer


def evaluate(ledger, rules, masks, batch=90):
    require(len(rules) == len(masks) and batch >= 1, "Missing choices")
    for start in range(0, len(rules), batch):
        part = slice(start, start + batch)
        selected = masks[part]
        scores = result_table(ledger, selected)
        i = np.arange(ledger.n)
        scores["grounded"] = (ledger.f1[i, selected] * ledger.source[i, selected]).mean(axis=1)
        for j, v in enumerate(rules[part]):
            yield dict(
                **v.json(), price=PRICES[v.step], **{k: float(z[j]) for k, z in scores.items()}
            )


def choose(rows):
    for key in FAMILIES:
        yield from leaders([v for v in rows if v["family"] == key])


def restore(rows):
    expected = set(product((*RULES, *CAPPED), FAMILIES))
    require(
        len(rows) == len(expected) and {(v["tag"], v["family"]) for v in rows} == expected,
        "Missing selected policies",
    )
    return [
        (v["tag"], Setting(**{k: v[k] for k in Setting.__dataclass_fields__}).checked())
        for v in rows
    ]
