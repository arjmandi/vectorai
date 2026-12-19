"""Literal and cue integrity under alternative source segmentations, after final placement."""

import numpy as np

from .chervil import original_spans
from .guten import check
from .nutmeg import BASE
from .nutmeg_place import INDEX, NAMES, NESTED, OLD
from .oregano import ARMS
from .oregano_answer import RULES as ANSWER
from .oregano_display import CONDITIONS, MENU, UNIFORM
from .oregano_place import audit, included, pin
from .oregano_zoom import COSTS, targets

LAYERS = ("cue", "hard", "wide")
EXTRA = ("split", "missing", "missing_with_text")
STATS = (*COSTS, *(f"{tag}_{k}" for tag in LAYERS for k in EXTRA))
ADDED = INDEX[:, 2:].ravel()
DUPLICATE = INDEX[:, :2].ravel()
OLD_INDEX = (
    np.arange(len(ARMS) * len(CONDITIONS) * len(MENU))
    .reshape(len(ARMS), len(CONDITIONS), len(MENU))[:, OLD]
    .ravel()
)
SHIFT = (
    "changed",
    "gained",
    "lost",
    "gain_missing",
    "loss_missing",
    "net_clean",
    "name_gain",
    "name_loss",
)


def omissions(x, scope):
    """Test uncovered gaps adjacent to the first and last word of each displayed run."""
    n = len(scope.cue)
    a, z = x[..., 0], x[..., 1]
    sel = a >= 0
    check((a[sel] < z[sel]).all() and (z[sel] <= n).all())
    a = np.where(sel, a, n)
    z = np.where(sel, z, n)
    begin = np.zeros_like(z)
    begin[..., 1:] = z[..., :-1]
    end = np.full_like(a, n)
    end[..., :-1] = a[..., 1:]
    check((begin <= a).all() and (end >= z).all())
    prefix = np.empty(n + 1, "i")
    prefix[0] = 0
    np.cumsum(scope.cue, dtype="i", out=prefix[1:])
    left = np.maximum(scope.left[a], begin)
    right = np.minimum(scope.right[z], end)
    missing = (prefix[a] > prefix[left]) | (prefix[right] > prefix[z])
    partial = (~scope.valid[a]) | (~scope.valid[z])
    check((missing <= partial).all())
    return (sel & partial).any(-1), (sel & missing).any(-1)


def transitions(measures, runs, fees):
    text = measures[0]
    correct = measures[5]
    miss = fees[:, :, STATS.index("wide_missing")].astype(bool)
    reference = INDEX[:, BASE : BASE + 1]
    compare = np.broadcast_to(reference, INDEX.shape).ravel()
    delta = (runs != runs[compare]).any((2, 3))
    gains = text & ~text[compare]
    losses = ~text & text[compare]
    name_gain = correct & ~correct[compare]
    name_loss = ~correct & correct[compare]
    check(((gains | losses | name_gain | name_loss) <= delta).all())
    clean = (gains & ~miss).astype("i1") - (losses & ~miss)
    return np.stack(
        [delta, gains, losses, gains & miss, losses & miss, clean, name_gain, name_loss], axis=-1
    )


def position(p, d, structure, old, cut, i, t, prior):
    runs = d["runs"].reshape(len(NAMES), 3, 3, 2)
    texts, longs, both = targets(runs, t, p.ids)
    present, issued, correct = np.zeros((3, len(NAMES), 3), bool)
    fees = np.zeros((len(NAMES), 3, len(STATS)), "u1")
    for j in range(len(ARMS)):
        h = j * len(ANSWER)
        n = old["sizes"][i, h]
        top = tuple(map(tuple, old["word"][i, h, :n]))
        answer = tuple(map(tuple, old["source"][i, h, :n]))
        if n:
            check(answer == original_spans(p.ids, top))
        sent = bool(n and old["scores"][i, h, 0] >= cut[h, 0])
        for r, g in enumerate(structure.guards):
            ix = INDEX[j, r]
            q = runs[ix]
            lock = pin(g, top)
            check(bool(lock) == bool(d["locked"][j, r]))
            words, count, nested = audit(q, p.ids, g, UNIFORM, [(lock, np.arange(len(q)))])
            fees[ix, :, 0] = words
            fees[ix, :, 1] = count
            fees[ix, 1:, 2] = ~nested
            fees[ix, :, 3] = words == 0
            if n:
                present[ix] = included(q, top)
                if sent:
                    issued[ix] = present[ix]
                    if answer in t.text:
                        correct[ix] = present[ix]
    measures = np.stack((texts, longs, both, present, issued, correct))
    check((np.diff(measures[:, NESTED].astype("i"), axis=2) >= 0).all())
    check((correct <= texts).all() and (correct <= issued).all() and (issued <= present).all())
    check(np.array_equal(measures[:, DUPLICATE], prior[:, OLD_INDEX]))
    for j, g in enumerate((structure.guards[0], structure.core, structure.guards[BASE])):
        partial, missing = omissions(runs, g)
        fees[:, :, 4 + 3 * j : 7 + 3 * j] = np.stack((partial, missing, missing & texts), axis=-1)
    check(not fees[INDEX[:, BASE], :, 4:].any())
    check(not fees[INDEX[:, [0, 4, 5, 6]], :, 4:7].any())
    check(not fees[INDEX[:, [5, 6]], :, 7:10].any())
    return measures[:, ADDED], fees, transitions(measures, runs, fees)
