"""Same book and address denominator for signed, conventional and projected controls."""

import numpy as np
from scipy.special import expit

from .azalea_grade import META, PROOFS, TERMS
from .gardenia_display import ESTIMATES, MENUS
from .gardenia_flow import Intervals
from .gardenia_model import ESTIMATES as HEADS
from .gardenia_model import MODES, target
from .guten import WIDTHS, check


def groups(names):
    projected = np.array(
        [k.startswith(("full_flow_", "full_joint_", "bare_flow_", "bare_joint_")) for k in names]
    )
    suitable = np.array([k in MENUS for k in names])
    full = np.array([k.startswith("full_") for k in names])
    bare = np.array([k.startswith("bare_") for k in names])
    solved = np.array([k.endswith("__coupled") for k in names])
    independent = np.array([k.endswith("__independent") for k in names])
    signed = np.array(["_signed_" in k for k in names])
    prior = suitable & ~projected
    check(suitable.sum() == 225 and prior.sum() == 165 and projected.sum() == 60)
    return dict(
        control=prior,
        ordered=prior & ~independent,
        exact=prior & solved,
        signed=signed,
        full=full & prior,
        ablation=bare,
        chosen=projected & full & solved,
        rival=full & prior & solved,
        reduced=bare & projected & solved,
    )


def select(counts, names=MENUS):
    check(tuple(names) == MENUS and counts.shape == (len(MENUS), 3))
    mask = groups(names)
    best = counts[mask["control"]].max(0)

    def leader(which):
        return max(
            np.flatnonzero(mask[which]),
            key=lambda i: (int((counts[i] - best).min()), int(counts[i].sum()), -int(i)),
        )

    j = leader("chosen")
    b = leader("rival")
    t = leader("reduced")
    return dict(
        questions=480,
        policy=names[j],
        rival=names[b],
        reduced=names[t],
        minimum=(counts[j] - best).min(),
        margin=(counts[j] - best).sum(),
        **dict(zip(META, counts[j], strict=True)),
        **{"best_" + k: v for k, v in zip(META, best, strict=True)},
    )


def summaries(book, names, panel, lost, ceiling, unique, storage):
    decisions = []
    books = []
    cert = []
    for j, k in enumerate(names):
        s = panel[:, j].sum(0)
        books.append(
            dict(
                book=book,
                method=k,
                n=len(panel),
                **dict(zip(META, s[:, 0], strict=True)),
                hits=s[:, 0].sum(),
                lost=lost[:, j].sum(),
                cases=(lost[:, j].sum(1) > 0).sum(),
            )
        )
        for i, width in enumerate(WIDTHS):
            decisions.append(
                dict(
                    book=book,
                    method=k,
                    width=width,
                    n=len(panel),
                    **dict(zip(TERMS, s[i], strict=True)),
                    predicted=storage["gain"][:, j, i].sum(),
                )
            )
    for j, key in enumerate((*ESTIMATES, *names[len(MENUS) :])):
        a = storage["proof"][:, j]
        info = dict(zip(PROOFS, a.sum(0), strict=True))
        check(
            (a[:, 5] >= a[:, 8]).all() and (a[:, 8] >= a[:, 7]).all() and (a[:, 7] >= a[:, 6]).all()
        )
        name = key + "__coupled" if key in ESTIMATES else key
        check(np.array_equal(a[:, 7], storage["gain"][:, names.index(name)].sum(1)))
        cert.append(
            dict(
                book=book,
                estimate=key,
                n=len(a),
                settled=(a[:, 7] == a[:, 8]).sum(),
                improved=(a[:, 7] > a[:, 6]).sum(),
                incompatible=(a[:, 8] < a[:, 5]).sum(),
                maxgap=(a[:, 8] - a[:, 7]).max(),
                **info,
            )
        )
    stats = dict(
        book=book, requests=len(panel), views=int(np.prod(panel.shape[:3])), distinct=unique
    )
    for i, k in enumerate(("plain", "guard", "whole")):
        stats.update({k + "_" + s: v for s, v in zip(META, ceiling[:, i].sum(0), strict=True)})
    return decisions, books, cert, [stats]


def error(a, b):
    v = a - b
    return float(v @ v)


def losses(book, forecasts, task):
    """Score average squared errors for all apertures. Check the joint projection inequality."""
    rows = []
    for i, spans in enumerate(task.spans):
        sl = slice(*forecasts["ptr"][i : i + 2])
        pairs = forecasts["pairs"][sl]
        truth, p = target(pairs, forecasts["intervals"][sl], spans)
        f = Intervals.make(pairs)
        ok = bool(p.sum() <= 1)
        for k in MODES:
            u = expit(forecasts[k + "_logits"][sl, 0])
            r = forecasts[k][sl, HEADS.index("direct")]
            for index, name in enumerate(HEADS):
                mass = forecasts[k][sl, index]
                actual = f.cdf(mass)
                if name == "signed":
                    check(np.max(np.abs(actual - u)) < 1.0e-10)
                gain = offset = 0.0
                if name in ("flow", "joint"):
                    kind = int(name == "joint")
                    obj = error(actual, u) + kind * error(mass, r)
                    gap, extra = forecasts[k + "_detail"][2 * i + kind, [1, 4]]
                    check(np.isclose(obj, 2 * extra, atol=1.0e-12, rtol=1.0e-10))
                    gain = (
                        error(u, truth)
                        - error(actual, truth)
                        + kind * (error(r, p) - error(mass, p))
                    )
                    offset = gain - obj + 2 * gap
                    if ok:
                        check(offset >= -1.0e-9)
                rows.append(
                    dict(
                        mode=k,
                        forecast=name,
                        questions=1,
                        probes=len(pairs),
                        coherent=int(ok),
                        repeated=int(len(spans) > 1),
                        available=int(bool(spans)),
                        visible=int(p.any()),
                        minimal=int(p.sum()),
                        yes=int(truth.sum()),
                        top=int(p[mass.argmax()]),
                        utility=error(actual, truth),
                        mass=error(mass, p),
                        raw=error(u, truth),
                        prior=error(r, p),
                        decreased=int(error(u, truth) > error(actual, truth) + 1.0e-10),
                        worse=int(error(u, truth) < error(actual, truth) - 1.0e-10),
                        negative=int((mass < 0).sum()),
                        law=int(mass.min() >= -1.0e-10 and mass.sum() <= 1.0 + 1.0e-10),
                        gain=gain,
                        slack=offset,
                    )
                )
    totals = []
    for k in MODES:
        for name in HEADS:
            selected = [r for r in rows if r["mode"] == k and r["forecast"] == name]
            check(len(selected) == len(task.spans))
            z = {
                v: sum(r[v] for r in selected)
                for v in rows[0]
                if v not in ("mode", "forecast", "slack")
            }
            totals.append(
                dict(
                    book=book,
                    mode=k,
                    forecast=name,
                    **z,
                    minimum_slack=min(r["slack"] for r in selected if r["coherent"]),
                )
            )
    return totals
