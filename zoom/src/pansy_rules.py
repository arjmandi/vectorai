"""Calibrated value of the current proposal versus seeking other sources."""

from itertools import product

import numpy as np

from . import nectarine
from .guten import check
from .lychee import FLOOR, MODES
from .nectarine import NAMESP, PREM, SIZE, routes
from .pansy_fit import DEFAULT, NAMES

BUDGET = (1472, 1504, SIZE, 1600, 1664, 1775)
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)
STRENGTH = (1.0, 0.5)
FORMULA = (*product(("package", "risk"), PREM), ("words", (0, 0)))
CONFIDENCE = (("raw", 1.0), *product(NAMES[1:], STRENGTH))
OFFERS = tuple((*c, *r) for c, r in product(CONFIDENCE, FORMULA))
OLD = ("raw", 1.0, "package", (2, 8))
EARLIER = ("nectarine", 1.0, "package", (2, 8))
SHELF = (*OFFERS, EARLIER)
CAT = tuple(
    (path, *offer, scale)
    for path, offer, scale in product(NAMESP, SHELF, SCALES)
    if offer != EARLIER or scale == 1
)
MAIN = ("original", DEFAULT, 1.0, "package", (2, 8), 1.0)
PRIMARY = CAT.index(MAIN)
TOTAL = len(CAT)
LABELS = ("route", "forecast", "strength", "price", "premium", "scale")
POSITION = {key: i for i, key in enumerate(CAT)}
OFFSET = {key: i for i, key in enumerate(SHELF)}
check(len(CAT) == TOTAL == 6024 and len(POSITION) == TOTAL and len(SHELF) == 302)


def old(i, correction=False):
    return POSITION[(CAT[i][0], *(EARLIER if correction else OLD), 1.0)]


def details(i):
    route, forecast, strength, price, (u, v), scale = CAT[i]
    return dict(
        route=route,
        forecast=forecast,
        strength=strength,
        price=price,
        late_weight=u,
        low_weight=v,
        scale=scale,
    )


def schedule(i):
    record = CAT[i]
    a = NAMESP.index(record[0])
    m, _, h, s, r = routes()[a]
    return a, m, OFFSET[record[1:-1]], record[-1], h, s, r


def offers(item, x, premium):
    """Conventional risk and the most optimistic bundle probability per read."""
    n = len(item["chosen"])
    u, v = premium
    w = 1 + u * (np.arange(8) >= 3) + v * (np.argsort(item["order"], axis=1) >= 3)
    bundle = np.full_like(x, FLOOR, dtype=float)
    risk = bundle.copy()
    for p in item["forecast"]:
        weighted = w * p
        top = weighted[np.arange(n), item["chosen"]]
        credit = top * x
        np.maximum(risk, 1 + ((w - 1) * p).sum(1) - credit, out=risk)
        for k, total in enumerate(np.sort(weighted, axis=1)[:, ::-1].cumsum(1).T, 1):
            np.maximum(bundle, (total - credit) / k, out=bundle)
    return bundle, risk


def opening(item, prediction, first):
    check(tuple(prediction["names"]) == NAMES)
    n = len(item["chosen"])
    p = prediction["pred"]
    check(p.shape == (len(MODES), len(NAMES), n))
    check(np.allclose(p[:, 0], 1 - item["empty_risk"], rtol=0, atol=1e-14))
    check(np.all(item["forecast"] >= 0) and np.all(item["forecast"].sum(2) <= 1 + 1e-9))
    ans = np.full((len(MODES), len(SHELF), n), np.nan)
    records = []
    for m in range(len(MODES)):
        x = np.stack([g * p[m, NAMES.index(f)] + (1 - g) * p[m, 0] for f, g in CONFIDENCE])
        for pr in PREM:
            b, r = offers(item, x, pr)
            for k, c in enumerate(CONFIDENCE):
                ans[m, OFFSET[(*c, "package", pr)]] = b[k]
                ans[m, OFFSET[(*c, "risk", pr)]] = r[k]
        for k, c in enumerate(CONFIDENCE):
            ans[m, OFFSET[(*c, "words", (0, 0))]] = np.maximum(FLOOR, 1 - x[k])
        (o,) = {o for j, o, _, _, _ in routes() if m == j}
        base = ans[m, OFFSET[OLD]]
        discrepancy = float(np.max(np.abs(base - first[o])))
        check(discrepancy <= 1e-14)
        base[:] = first[o]
        reference = nectarine.packages(item, m, (2, 8))
        r, _, c, _ = nectarine.MAIN[2:]
        ans[m, OFFSET[EARLIER]] = reference[nectarine.RISKS.index(r), nectarine.CHANGES.index(c)]
        records.append(
            dict(
                mode=MODES[m],
                old_error=discrepancy,
                first=o,
                offers=len(SHELF),
                n=n,
                low=float(ans[m].min()),
                high=float(ans[m].max()),
            )
        )
    check(np.isfinite(ans).all() and np.min(ans) > 0)
    return ans, records
