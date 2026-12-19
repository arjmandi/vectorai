"""Grade only committed source locations. No training or ungraded predictions here."""

import numpy as np

from .azalea_display import ESTIMATES, MENUS, decode
from .azalea_scope import Guard, contains
from .guten import WIDTHS, check

META = ("short", "mid", "long")
TERMS = ("hit", "words", "pieces", "markers", "guarded", "broken", "partial", "empty", "placed")
PROOFS = (
    "hypotheses",
    "cells",
    "expanded",
    "calls",
    "states",
    "independent",
    "greedy",
    "lower",
    "upper",
)


def readout(shelf, guard, runs, mark, spans):
    """Two separate checks on the returned pieces, literal and coordinate."""
    observed = guard.inspect(runs)
    physical = []
    for a, b in runs:
        for j, u, v, text in shelf.window(a, b):
            check(
                len(text.split()) == v - u
                and text == shelf.chunks[j][shelf.begin[u] : shelf.end[v - 1]]
            )
            physical.append((j, u, v, text))
    hit = int(bool(mark.target and any(mark.target in x.lower() for *_, x in physical)))
    expected = any(any(j == k and u <= a < b <= v for j, u, v, _ in physical) for a, b, k in spans)
    check(hit == expected)
    words = sum(v - u for _, u, v, _ in physical)
    check(words == observed["words"])
    v = dict(
        hit=hit,
        words=words,
        pieces=len(physical),
        empty=int(not physical),
        placed=int(any(j == mark.original for j, *_ in physical)),
        **{k: observed[k] for k in ("markers", "guarded", "broken", "partial")},
    )
    return np.asarray([v[k] for k in TERMS], "i")


def limits(guard, task):
    items = []
    for spans in task.spans:
        row = []
        for tag in ("plain", "guard", "whole"):
            best = len(guard.cue) + 1
            for a, b, _ in spans:
                u, v = (a, b) if tag == "plain" else guard.close(a, b, tag == "whole")
                best = min(best, v - u)
            row.append(best)
        items.append(row)
    fits = np.asarray(items)[:, :, None] <= np.asarray(WIDTHS)
    check(np.array_equal(fits[:, 0], task.fits()))
    return fits


def evaluate(shelf, marks, task, storage, names):
    guard = Guard.from_shelf(shelf)
    ceiling = limits(guard, task)
    panel = np.empty((30, len(names), 3, len(TERMS)), "i")
    lost = np.zeros((30, len(names), 2), "i")
    check(len(marks) == len(task.spans) == 30)
    unique = 0
    cache = {}
    for i, j, k, path in decode(storage, names):
        if j == 0:
            cache = {}
        for d, runs in enumerate(path):
            if runs not in cache:
                cache[runs] = readout(shelf, guard, runs, marks[i], task.spans[i])
                unique += 1
            v = cache[runs]
            panel[i, j, d] = v
            check(v[1] <= WIDTHS[d])
            tier = 0 if k == "unprotected" else 2 if k == "sentences" else 1
            check(v[0] <= ceiling[i, tier, d])
            if tier:
                check(not v[TERMS.index("broken")])
            if tier == 2:
                check(not v[TERMS.index("partial")])
            if d:
                before = path[d - 1]
                old = sum(b - a for a, b in before)
                same = sum(max(0, min(b, y) - max(a, x)) for a, b in before for x, y in runs)
                lost[i, j, d - 1] = old - same
                check(0 <= same <= old and (same == old) == contains(runs, before))
                if not k.endswith("__independent"):
                    check(old == same and panel[i, j, d - 1, 0] <= v[0])
    return panel, lost, ceiling, unique


def groups(names):
    joint = np.array([k.startswith("joint_") for k in names])
    direct = np.array([k.startswith(("direct_", "prior__")) for k in names])
    use = np.array([k.endswith("__coupled") for k in names])
    diagnostics = np.array([k in ("sentences", "unprotected") for k in names])
    check(np.all((direct | joint) == ~diagnostics) and direct.sum() == 45 and joint.sum() == 40)
    return dict(
        direct=direct, joint=joint, chosen=joint & use, rival=direct & use, additional=joint & ~use
    )


def select(counts, names=MENUS):
    check(tuple(names) == tuple(MENUS) and counts.shape == (len(MENUS), 3))
    masks = groups(names)
    best = counts[masks["direct"]].max(0)

    def leader(which):
        ids = np.flatnonzero(masks[which])
        return max(
            ids, key=lambda i: (int((counts[i] - best).min()), int(counts[i].sum()), -int(i))
        )

    j = leader("chosen")
    b = leader("rival")
    return dict(
        questions=480,
        policy=names[j],
        rival=names[b],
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
