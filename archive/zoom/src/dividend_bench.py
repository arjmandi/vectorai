"""Add five possible free replies to the exact fixed-depth cost comparison."""

import numpy as np

from .beacon import require
from .beacon_stats import QUALITY, transforms
from .channel import unpack_policy
from .dividend_policy import FREE, ZERO
from .menu_bound import SCALE, Problem, check
from .rescue_fixed import FIXED as PRIOR

FIXED = PRIOR + FREE


def column(rows, exact):
    require(
        rows and all(r["reads"] == r["tokens"] == 0 and r["n"] > 0 for r in rows),
        "Invalid free response",
    )
    use = [
        r
        for r in exact
        if r["panel"] in {s["panel"] for s in rows} and r["method"] == rows[0]["method"]
    ]
    require(
        len(use) == len({r["panel"] for r in use}) == len({r["panel"] for r in rows})
        and sum(int(r["n"]) for r in use) == sum(r["n"] for r in rows),
        "Missing exact grades",
    )
    extra = [sum(int(r[k]) for r in use) for k in QUALITY]
    for k, c in zip(QUALITY, extra, strict=True):
        require(
            abs(c / SCALE + sum(r[k] for r in rows)) < 1e-9,
            "Exact grades disagree with article means",
        )
    return [0, *extra]


def extend(task, local, exact):
    (candidates,) = task.blocks
    require(
        len(candidates) == len(PRIOR)
        and list(candidates[PRIOR.index("retrieval_0")]) == column(local[ZERO[-1]], exact),
        "Different old free quotation",
    )
    return Problem([list(candidates) + [column(local[k], exact) for k in FREE]], task.budget)


def audit(panel, prior, old, task, current):
    require(panel.name == old["panel"] == current["panel"], "Mismatched panels")
    before = check(prior, *unpack_policy(old))
    w, price = unpack_policy(current)
    now = check(task, w, price)
    require(now.exact and before.exact and now.high <= before.high, "Invalid optimum certificate")
    (mix,) = w
    step = panel.counts[0] * SCALE
    limit = dict(
        panel=panel.name,
        candidates=len(FIXED),
        active=len(mix),
        earlier=float(before.high / step),
        reads=float(now.high / step),
        reduction=float((before.high - now.high) / step),
        **{
            k: float(-s / (n * SCALE))
            for k, s, n in zip(QUALITY, now.losses, panel.counts, strict=True)
        },
    )
    shares = [
        dict(panel=panel.name, method=FIXED[i], share=float(v)) for i, v in sorted(mix.items())
    ]
    return limit, shares


def enhance(panel, prior, local):
    w, names, former, _ = prior
    scores = former.copy()
    labels = list(names)
    ref = panel.controls["retrieval_8"]
    for k in FREE:
        bank = local[k]
        header = ("panel", "article", "n", "n_late", "n_hard")
        require(
            [[t[x] for x in header] for t in bank] == [[t[x] for x in header] for t in ref],
            "Changed article pairing",
        )
        y = transforms(bank, w, ("f1",))["f1"]
        if y[0] > scores[0, 0]:
            labels[0] = k
        scores[:, 0] = np.maximum(scores[:, 0], y)
    require(
        (scores >= former).all() and np.array_equal(scores[:, 1:], former[:, 1:]),
        "Unexpected change after purchase",
    )
    result = dict(
        panel=panel.name,
        old=names[0],
        current=labels[0],
        before=former[0, 0],
        after=scores[0, 0],
        improved=int(np.count_nonzero(scores[1:, 0] > former[1:, 0] + 1e-12)),
        draws=len(w) - 1,
    )
    return (w, labels, scores, former), result
