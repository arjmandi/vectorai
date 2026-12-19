"""Common menu of direct, numerical and nested choices. Never takes a target."""

import numpy as np

from .acacia_features import PANEL
from .acacia_flow import STAGES, Q, certificate, implication, solve, square
from .acacia_path import PLACEMENTS, Market
from .guten import check

LAST = "certified_1024"
MAIN = LAST + "__coupled"
DIRECT = (*PANEL, "implications", "mixture")
TRACE = tuple(f"certified_{j}" for j in STAGES)


def forecast_names(pick):
    check(0 <= pick < len(PANEL))
    return (*DIRECT, *TRACE, *(f"repair_{s}" for j, s in enumerate(PANEL) if j != pick))


def names(pick):
    return tuple(k + "__" + s for k in forecast_names(pick) for s in PLACEMENTS)


def source(pick):
    return np.array(
        [
            *range(len(PANEL)),
            *([pick] * (2 + len(STAGES))),
            *(j for j in range(len(PANEL)) if j != pick),
        ],
        "i",
    )


def predictions(a, prior, pick):
    n = len(prior)
    check(prior.shape == (n, len(PANEL)) and prior.dtype == np.dtype("i4"))
    raw = prior.astype("i8").T
    p = raw[pick]
    programs = forecast_names(pick)
    v = list(raw)
    low = [0] * len(raw)
    high = [square(x) for x in raw]
    work = [(0, 0, 0)] * len(raw)
    u, d = implication(p, a)
    track = solve(p, a)
    final = track[-1]
    v.extend((u, final.raw))
    low.extend((d, final.raw_gain))
    high.extend((final.upper, final.raw_upper))
    work.extend([(0, 0, 0), (final.count, final.transfers, final.columns)])
    for i, x in enumerate(raw):
        if i != pick:
            track.append(solve(x, a, verify=False)[-1])
    for step in track:
        v.append(step.values)
        low.append(step.lower)
        high.append(step.upper)
        work.append((step.count, step.transfers, step.columns))
    check(len(programs) == len(v) == 31)
    upper = np.asarray(high, "i8")
    lower = np.asarray(low, "i8")
    check((upper >= lower).all() and (np.delete(lower, programs.index("mixture")) >= 0).all())
    vals = np.stack(v, axis=1).astype("i")
    check(vals.min() >= 0 and vals.max() <= Q)
    return dict(values=vals, lower=lower, upper=upper, work=np.array(work, "i"))


def place(r, v):
    m = Market.make(r.views)
    out = [m.choose(u.astype("i8")) for u in v["values"].T]
    v["choices"] = np.stack([z[0] for z in out])
    v["margins"] = np.stack([z[1] for z in out])
    return v


def validate(r, v, prior, pick, full=True):
    count = len(forecast_names(pick))
    check(v["values"].shape == (len(r.views), count) and v["values"].dtype == np.dtype("i4"))
    check(np.array_equal(v["values"][:, : len(PANEL)], prior))
    check(v["choices"].shape == (count, 3, 3) and v["margins"].shape == (count, 4))
    check(v["work"].shape == (count, 3) and (v["work"] >= 0).all())
    low, high = v["lower"], v["upper"]
    check(low.shape == high.shape == (count,) and (low <= high).all())
    j = len(DIRECT)
    check(
        (np.diff(low[j : j + len(STAGES)]) >= 0).all()
        and (np.diff(high[j : j + len(STAGES)]) <= 0).all()
    )
    if full:
        h = r.outcome.flags().astype("i8")
        for i, k in enumerate(source(pick)):
            if i >= len(PANEL):
                check(
                    certificate(prior[:, k].astype("i8"), v["values"][:, i].astype("i8"), h)
                    == low[i]
                )
    return v


def stack(items):
    ptr = np.cumsum([0, *(len(z["values"]) for z in items)], dtype="i8")
    return dict(
        ptr=ptr,
        values=np.vstack([z["values"] for z in items]),
        **{k: np.stack([z[k] for z in items]) for k in items[0] if k != "values"},
    )


def row(d, i):
    a, b = d["ptr"][i : i + 2]
    return dict(
        values=d["values"][a:b], **{k: v[i] for k, v in d.items() if k not in ("ptr", "values")}
    )
