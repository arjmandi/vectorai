"""Development selection for integrated and matched conditional readers."""

import numpy as np

from .azalea_grade import META, PROOFS, TERMS
from .guten import WIDTHS, check
from .magnolia_display import ESTIMATES, MENUS


def groups(names):
    integral = np.array([k.startswith("integral_") for k in names])
    tangent = np.array([k.startswith("tangent_") for k in names])
    direct = np.array([k.startswith(("direct_", "raw_")) for k in names])
    coupled = np.array([k.endswith("__coupled") for k in names])
    learned = np.array([k.startswith("direct_") for k in names])
    diagnostics = np.array([k in ("sentences", "unprotected") for k in names])
    check(
        np.all((direct | integral | tangent) == ~diagnostics)
        and direct.sum() == 55
        and tangent.sum() == integral.sum() == 40
    )
    return dict(
        integral=integral,
        tangent=tangent,
        direct=direct,
        baseline=direct | tangent,
        chosen=integral & coupled,
        rival=learned & coupled,
        endpoint=tangent & coupled,
        additional=integral & ~coupled,
    )


def select(counts, names=MENUS):
    check(tuple(names) == tuple(MENUS) and counts.shape == (len(MENUS), 3))
    masks = groups(names)
    best = counts[masks["baseline"]].max(0)

    def leader(which):
        ids = np.flatnonzero(masks[which])
        return max(
            ids, key=lambda i: (int((counts[i] - best).min()), int(counts[i].sum()), -int(i))
        )

    j = leader("chosen")
    b = leader("rival")
    t = leader("endpoint")
    return dict(
        questions=480,
        policy=names[j],
        rival=names[b],
        endpoint=names[t],
        minimum=(counts[j] - best).min(),
        margin=(counts[j] - best).sum(),
        **{k: v for k, v in zip(META, counts[j], strict=True)},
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
