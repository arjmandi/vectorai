"""Separate changes in the first bid from changes in the final suggestion."""

import numpy as np

from .cashew_grade import METRICS
from .guten import check
from .sumac import MODES
from .switch import CASES, key

TRACKS = ("own", "first", "reverse")
FIELDS = (
    "depth",
    "order",
    "price",
    "credit",
    "offers",
    "peak",
    "posterior",
    "raw",
    "score",
    "nonempty",
)
TARGETS = METRICS[:4]
TRIES = (0, 488, 7055, 10000)


def label(track, schedule, shuffle):
    return track + "_" + key(schedule, shuffle)


def longest(traces, reverse=False):
    """Use one intact full trajectory per request, chosen before opening any labels."""
    traces = list(traces)
    if reverse:
        traces.reverse()
    depths = np.stack([e["depth"] for e in traces])
    ix = depths.argmax(0)
    w = np.arange(len(ix))
    record = {k: np.stack([e[k] for e in traces])[ix, w] for k in FIELDS}
    check(np.array_equal(record["depth"], depths.max(0)))
    return record


def set_opening(e, opening):
    n, m = e["price"].shape
    d = e["depth"]
    check(opening.shape == (n,) and (opening > 0).all() and np.isfinite(opening).all())
    check(d.shape == (n,) and (d >= 0).all() and (d <= m).all())
    check(np.array_equal(e["price"] > 0, np.arange(m) < d[:, None]))
    # No later raw offer in Dispatch.receive depends on the opening value.
    first = d > 0
    price = e["price"].copy()
    price[first, 0] = opening[first]
    offer = np.where(first, e["offers"], opening)
    check((offer[d == m] <= 0).all())
    full = np.column_stack((price, np.zeros(n)))
    full[np.arange(n), d] = np.maximum(offer, 0.0)
    return dict(e, price=price, offers=offer), full


def components(ss, cc, sc, cs):
    # First letter is the schedule. The second determines the ending proposal.
    a, b = sc - cc, ss - cs
    c, d = cs - cc, ss - sc
    out = dict(
        total=ss - cc,
        allocation=(a + b) / 2,
        proposal=(c + d) / 2,
        allocation_first=a,
        allocation_last=b,
        proposal_first=c,
        proposal_last=d,
        interaction=b - a,
    )
    check(np.allclose(out["allocation"] + out["proposal"], out["total"], rtol=0, atol=2e-10))
    check(np.allclose(out["interaction"], d - c, rtol=0, atol=2e-10))
    return out


def intervals(x):
    check(x.ndim == 1 and len(x) > 1 and np.isfinite(x).all())
    y = x[1:]
    a, b, c, d = np.quantile(y, [0.025, 0.975, 0.0125, 0.9875])
    return dict(
        delta=x[0], lo=a, hi=b, two_lo=c, two_hi=d, positive=int((y > 1e-10).sum()), draws=len(y)
    )


def report(results, reference, history):
    n = reference["count"]
    check(n.shape == (10001, 4) and (n > 0).all())
    expected = {label(t, m, s) for t in TRACKS for m, s in CASES}
    need = {label("own", m, s) for m, s in CASES}
    check(need <= set(results) <= expected)
    structure = []
    change = []
    for track in TRACKS:
        values = {}
        for m, s in CASES:
            tag = label(track, m, s)
            if tag not in results:
                continue
            dat = results[tag]
            check(
                dat.shape == (len(n), len(MODES), 4)
                and (dat >= -1e-8).all()
                and (dat <= n[:, None] + 1e-8).all()
            )
            if track == "own":
                old = history["metrics_" + key(m, s)][:, :4]
                check(np.allclose(dat[:, MODES.index(m)], old, rtol=0, atol=1e-8))
            for j, g in enumerate(MODES):
                z = 100 * dat[:, j] / n
                values[m, s, g] = z
                structure.append(
                    dict(
                        track=track,
                        bids=m,
                        shuffle=s,
                        proposal=g,
                        **dict(zip(TARGETS, z[0], strict=True)),
                    )
                )

        def add(m, k, metric, x, track=track):
            change.append(dict(track=track, rival=m, component=k, metric=metric, **intervals(x)))

        for m in MODES:
            for j, k in enumerate(TARGETS):
                if (m, 0, m) in values and (m, 1, m) in values:
                    add(m, "vs_shuffle", k, values[m, 0, m][:, j] - values[m, 1, m][:, j])
                a = "solve"
                if m == a or not all((u, 0, u) in values for u in (m, a)):
                    continue
                contrast = components(
                    *(values[b, 0, p][:, j] for b, p in ((a, a), (m, m), (a, m), (m, a)))
                )
                for name, x in contrast.items():
                    add(m, name, k, x)
    return structure, change
