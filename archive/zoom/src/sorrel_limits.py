"""Answer-key opportunity audit only. No human coordinates enter a display chooser."""

import numpy as np

from .azalea_scope import spread
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .chervil import original_spans
from .chervil_field import METHODS, PRIMARY
from .fennel import CUE, NAMES
from .fennel_labels import coverage
from .guten import WIDTHS, check

INF = 10**9
MAIN = NAMES.index("average_half_mixed_keep")
RULE = METHODS.index(PRIMARY)
MARGINS = (0, 4, 12, 24, 64, INF)


def fit(runs, guard, whole=False, slots=3):
    if not runs:
        return INF
    closed = spread(guard.close(a, b, whole) for a, b in runs)
    gaps = sorted(closed[k][0] - closed[k - 1][1] for k in range(1, len(closed)))
    return sum(b - a for a, b in closed) + sum(gaps[: max(0, len(closed) - slots)])


def minimum(guard, proposals, targets, allowed):
    result = np.full(len(MARGINS), INF, "i")
    if len(allowed) == 0 or not targets:
        return result
    a, b = proposals[np.asarray(allowed)].T
    for target in targets:
        # One word from each extreme atom suffices before closure.
        left = guard.right[target[0][0] + 1] - 1
        right = guard.left[target[-1][1] - 1] + 1
        r = np.maximum(0, np.maximum(a - left, right - b))
        cost = (
            guard.right[np.minimum(len(guard.left) - 1, b + r)] - guard.left[np.maximum(0, a - r)]
        )
        result = np.minimum(result, np.min(np.where(r[:, None] <= MARGINS, cost[:, None], INF), 0))
    return result


def signals(e):
    a, b = e.src[:, 3:5].T
    overlap = np.minimum(b[None], b[:, None]) > np.maximum(a[None], a[:, None])
    np.fill_diagonal(overlap, False)
    involved = overlap.any(1)
    pc = e.pc.mean(1, dtype="d")[:, 1]
    ps = e.ps.mean(1, dtype="d")
    within = np.maximum(0, ps[:, 0] - ps[:, 1])
    across = np.maximum(0, ps[:, 1] - pc[e.father])
    return dict(
        n=1,
        crops=len(a),
        touch=int(involved.any()),
        involved=int(involved.sum()),
        top_touch=int(bool(len(pc)) and involved[pc.argmax()]),
        total=pc.sum(),
        on_overlap=pc[involved].sum(),
        guesses=len(ps),
        exact_bad=int((within > 0).sum()),
        parent_bad=int((across > 0).sum()),
        exact_page=int((within > 0).any()),
        parent_page=int((across > 0).any()),
        exact_large=int((within > 0.05).any()),
        parent_large=int((across > 0.05).any()),
        exact_excess=within.sum(),
        parent_excess=across.sum(),
    )


def evaluate(e, truth, view, raw):
    guard = Scope.make(e.bits, "wide")
    texts = {k: t for k, t in visible_gold(truth, e.ids)[0].items() if t}
    widths = np.asarray(WIDTHS)
    costs = {k: fit(t, guard) for k, t in texts.items()}
    text = min(costs.values(), default=INF)
    cue = Scope.make(e.bits, "cue")
    narrow = min((fit(t, cue) for t in texts.values()), default=INF)
    whole = min((fit(t, guard, True) for t in texts.values()), default=INF)
    hits = np.zeros((len(view), 3), bool)

    def inside(i):
        low, high = e.src[:, i : i + 2].T
        return min(
            (costs[k] for k, t in texts.items() if np.any((low <= t[0][0]) & (high >= t[-1][1]))),
            default=INF,
        )

    for t in texts.values():
        hits |= coverage(view, t)
    parent = inside(1)
    crop = inside(3)
    best = int(np.argmax(e.pc[:, 0, 1])) if len(e.src) else -1
    proposals = np.array([(u[0][0], u[-1][1]) for u in e.unit], "i").reshape(-1, 2)
    same = [costs[k] for t in e.unit if (k := original_spans(e.ids, t)) in costs]
    exact = min(same, default=INF)
    r = int(raw[RULE, 1])
    result = dict(
        n=np.ones(3, bool),
        target=np.full(3, bool(truth.text)),
        visible=np.full(3, bool(texts)),
        guarded=widths >= text,
        whole=widths >= whole,
        parent=widths >= parent,
        crop=widths >= crop,
        exact=widths >= exact,
        display=hits[MAIN],
        narrow=widths >= narrow,
        oracle=hits.any(0),
        held=hits[~CUE].any(0),
    )
    for key, allowed in (
        ("all", np.arange(len(proposals))),
        ("raw", [r] if r >= 0 else []),
        ("best", np.flatnonzero(e.father == best)),
    ):
        values = minimum(guard, proposals, tuple(texts.values()), allowed)
        for radius, price in zip(MARGINS, values, strict=True):
            result[key + ("_any" if radius == INF else "_" + str(radius))] = widths >= price
    for line in (
        ("n", "target", "visible", "guarded", "parent", "crop", "exact"),
        ("guarded", "whole"),
        ("guarded", "held", "display"),
        ("visible", "narrow", "oracle", "held"),
        ("narrow", "guarded"),
        ("guarded", "all_any", "raw_any"),
        ("all_any", "best_any"),
    ):
        check(all((result[i] >= result[j]).all() for i, j in zip(line, line[1:], strict=False)))
    for k in (
        "guarded",
        "whole",
        "parent",
        "crop",
        "exact",
        "oracle",
        "held",
        "all_0",
        "all_4",
        "all_12",
        "all_24",
        "all_64",
        "all_any",
        "raw_any",
        "best_any",
    ):
        result["open_" + k] = result[k] & ~result["display"]
    return result, signals(e)
