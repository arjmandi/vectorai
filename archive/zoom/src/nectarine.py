"""Before purchasing any answer, how much could alternative compact votes disagree?"""

from collections import Counter
from itertools import product

import numpy as np

from .apricot import ACTIONS, ENTRY, NAMESP, PATHS
from .data import CACHE
from .guten import check
from .lychee import FLOOR, MODES, OPEN
from .lychee_grade import CATALOG
from .mango import DECODERS
from .mango_replay import offers
from .papaya_order import prob
from .quince import NAMES
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "nectarine"
PROPOSALS = ("maple", "sumac", "locator", "best_maple", "best_sumac")
DIST = ("position", "word", "exact", "sharp")
SIGNALS = tuple(product(DIST, (2, 3, 5))) + (("cross", 3),)
SHIFTS = ("half", "twice", "quarter_mix", "half_mix")
CHANGES = (("old", 0, "none"),) + tuple((*p, m) for p, m in product(SIGNALS, SHIFTS))
RISKS = ("lower", "mean", "product", "exact")
PREM = ((0, 0), (2, 8), (2, 32))
SCALES = (0.75, 1.0, 1.5)
CAT = tuple(product(NAMESP, ACTIONS, RISKS, PREM, CHANGES, SCALES))
MAIN = ("original", "selected", "lower", (2, 8), ("sharp", 3, "half"), 1.0)
PRIMARY = CAT.index(MAIN)
SIZE = 1535
BUDGET = (1408, 1472, 1504, SIZE, 1664, 1760)
BASE = 2048
DEFAULT = ("lower", (2, 8), CHANGES[0], 1.0)
check(ENTRY == 914 and len(CAT) == 15264)


def route(i):
    name, vote = CAT[i][:2]
    return NAMESP.index(name), ACTIONS.index(vote)


def old(i):
    return CAT.index((*CAT[i][:2], *DEFAULT))


def details(i):
    route_name, answer, risk, (u, v), (dist, k, change), scale = CAT[i]
    return dict(
        route=route_name,
        returned=answer,
        risk=risk,
        late_weight=u,
        low_weight=v,
        distance=dist,
        voters=k,
        intervention=change,
        scale=scale,
    )


def sharp(a, b, c):
    """Universal bound from sizes and intersection, attained for sets."""
    m = max(a, b)
    if not 0 <= c <= min(a, b):
        raise ValueError("invalid multiset counts")
    return 2 * (m - c) / (2 * m - c) if m else 0.0


def directed(a, b, u, v):
    """Minimize the overlap with v at each possible overlap with u."""
    costs = [0]
    for token, count in u.items():
        out = [a + 1] * (len(costs) + count)
        for k in range(count + 1):
            penalty = min(k, v[token])
            for i, y in enumerate(costs):
                out[i + k] = min(out[i + k], y + penalty)
        costs = out
    return max([0.0] + [2 * x / (a + x) - 2 * y / (b + x) for x, y in enumerate(costs) if x])


def maximum(u, v):
    """Largest absolute F1 gap over arbitrary word multisets including unseen words."""
    a, b = u.total(), v.total()
    if a < b:
        return maximum(v, u)
    c = sum((u & v).values())
    upper = sharp(a, b, c)
    if a == c or all(k <= v[t] or not v[t] for t, k in u.items()):
        return upper
    return max(directed(a, b, u, v), directed(b, a, v, u))


def distances(u, v, first, other):
    a, b = len(u), len(v)
    c = sum((Counter(u) & Counter(v)).values())
    left, r = first
    s, t = other
    return (
        1 - 2 * max(0, min(r, t) - max(left, s)) / (r - left + t - s),
        1 - 2 * c / (a + b) if a and b else 1.0,
        float(u != v),
        maximum(Counter(u), Counter(v)),
    )


def observations(d, q, documents, tokens):
    p = prob(q["source"])
    forecast = np.stack([p[NAMES.index(k)] for k in ("gather_field", "rescue_field")])
    source = p[NAMES.index("blend_75")]
    n = len(source)
    chosen = source.argmax(1)
    slots = offers(d, documents)
    proposal = [DECODERS.index(z) for z in PROPOSALS]
    mix = DECODERS.index("product")
    checks = np.empty((len(MODES), n, len(PROPOSALS), 4))
    cross = np.empty((len(MODES), n, 8))
    correction = np.zeros((len(MODES), n, 8, 3))
    risk = []
    for m in range(len(MODES)):
        a = d["choices"][m, np.arange(n), chosen]
        own = a[:, mix]
        risk.append(
            1 - np.stack((own[:, 5:7].min(1), own[:, 5:7].mean(1), own[:, 7], own[:, 2:4].min(1)))
        )
        for i, j in enumerate(chosen):
            cache = {}

            def bag(h, k, i=i, m=m, cache=cache):
                left, right = slots[m, i, h, k]
                key = (h, left, right)
                if key not in cache:
                    text = documents[d["ids"][i, h]][left:right]
                    cache[key] = tuple(tokens(text))
                return cache[key]

            u = bag(j, mix)
            checks[m, i] = [distances(u, bag(j, k), own[i, :2], a[i, k, :2]) for k in proposal]
            if not u:
                risk[-1][:, i] = 1.0
            c = Counter(u)
            for h in range(8):
                total = 0.0
                for slot, k in enumerate(proposal[:3]):
                    v = bag(h, k)
                    b = Counter(v)
                    value = maximum(c, b)
                    correction[m, i, h, slot] = sharp(len(u), len(v), sum((c & b).values())) - value
                    total += value
                cross[m, i, h] = total / 3
    check(
        np.allclose(cross[:, np.arange(n), chosen], checks[:, :, :3, 3].mean(2), rtol=0, atol=1e-14)
    )
    dist = [checks[:, :, :k, DIST.index(name)].mean(2) for name, k in SIGNALS[:-1]]
    dist.append((source[None] * cross).sum(2) / source.sum(1))
    out = dict(
        disagree=np.stack(dist, axis=1),
        correction=correction,
        risks=np.stack(risk),
        chosen=chosen,
        forecast=forecast,
        order=q["opening"],
        empty_risk=1 - d["choices"][:, np.arange(n), chosen, mix, 5:7].min(2),
    )
    check(all(np.isfinite(x).all() for x in out.values()))
    check(
        all(
            ((out[k] >= -1e-12) & (out[k] <= 1 + 1e-12)).all()
            for k in ("risks", "disagree", "empty_risk")
        )
    )
    check(correction.min() >= -1e-14)
    return out


def raw_risks(item, mode):
    x = item["risks"][mode]
    d = item["disagree"][mode]
    a = x[:, None, :]
    vals = np.stack(
        [
            np.minimum(1, a * (1 + 0.5 * d)),
            np.minimum(1, a * (1 + 2 * d)),
            0.75 * a + 0.25 * d,
            0.5 * a + 0.5 * d,
        ],
        axis=2,
    )
    result = np.concatenate((a, vals.reshape(len(x), -1, x.shape[1])), axis=1)
    # The unmodified controls must match exactly, even for empty normalized words.
    result[0, 0] = item["empty_risk"][mode]
    check(result.shape == (len(RISKS), len(CHANGES), len(item["chosen"])))
    return result


def packages(item, mode, premium):
    u, v = premium
    x = raw_risks(item, mode)
    n = x.shape[-1]
    weights = 1 + u * (np.arange(8) >= 3) + v * (np.argsort(item["order"], axis=1) >= 3)
    out = np.full_like(x, FLOOR)
    for proposal in item["forecast"]:
        weighted = proposal * weights
        top = weighted[np.arange(n), item["chosen"]]
        credit = top[None, None] * (1 - x)
        for k, total in enumerate(np.sort(weighted, axis=1)[:, ::-1].cumsum(1).T, 1):
            np.maximum(out, (total[None, None] - credit) / k, out=out)
    check(np.isfinite(out).all())
    return out


def routes():
    names = []
    for p in PATHS:
        o, h, s, r = CATALOG[p]
        name, tag, t = OPEN[o]
        check((tag, t, s, r) == ("product", "package", 1.0, 0.25))
        names.append((MODES.index(name), o, h, s, r))
    return names


def openings(item, ledger):
    out = {}
    for m, o, _, _, _ in routes():
        for p in PREM:
            if (m, p) not in out:
                z = packages(item, m, p)
                if p == (2, 8):
                    check(np.allclose(z[0, 0], ledger["first"][o], rtol=0, atol=1e-14))
                    z[0, 0] = ledger["first"][o]
                out[m, p] = z
    return out


def get(i, cube, ledger):
    m, _, h, s, r = routes()[route(i)[0]]
    risk, pr, change, scale = CAT[i][2:]
    x = cube[m, pr][RISKS.index(risk), CHANGES.index(change)]
    return x * scale, ledger["later"][h], s, r


def path(stage):
    check(stage in ("pilot", "tune", "check"))
    return HOME / (stage + "-signals.npz")


def reopen(stage):
    check_seals("NECTARINE-" + stage.upper() + "-SIGNALS")
    check({r["sha"] for r in table("nectarine_" + stage + "_signals")} == {digest(path(stage))})
    with np.load(path(stage)) as z:
        return dict(z)
