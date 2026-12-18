"""Reference-only comparisons and a best-case screen choice after the releases."""

import numpy as np

from . import saffron
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .fennel_labels import screen
from .guten import WIDTHS, check
from .tarragon_labels import common


def oldtext(z, book):
    t = book[0]
    out = np.zeros(z.shape[:2], bool)
    from .fennel_labels import coverage

    for marks in t.values():
        out |= coverage(z, marks)
    return out


def retained(old, new, units):
    """Check promised intervals directly in the recorded views, not in the solver mask."""
    correct = np.ones(new.shape[:2], bool)
    for k in range(3):
        q = old[k]
        for a, b in units:
            if a >= b or not ((q[:, 0] <= a) & (q[:, 1] >= b)).any():
                continue
            correct[:, k] &= ((new[:, k, :, 0] <= a) & (new[:, k, :, 1] >= b)).any(-1)
    return correct


def oracle(m, book):
    # Three single-width maxima with a feasible extension and a single path
    # maximizing total coverage. No answer-key layout escapes this routine.
    visible = oldtext(m.z[:, None], book)[:, 0]
    scores = np.column_stack([visible[:, None] * (m.scale[:, None] == np.arange(3)), visible])
    checks = {}
    for mask in ("all", "pointer", "wide", "free", "restricted"):
        allowed = m.mask(mask)
        pick = m.choose(scores, np.broadcast_to(allowed[:, None], scores.shape))
        value = visible[pick]
        maxima = value[:3].diagonal()
        check((value[3] <= maxima).all())
        checks["oracle_" + mask] = maxima
        checks["joint_" + mask] = value[3]
    return checks


def per_question(e, issued, t, menu, views, flag):
    wide = Scope.make(e.bits, "wide")
    cue = Scope.make(e.bits, "cue")
    check(np.array_equal(views[0], menu[saffron.BASE, :, :3]))
    a, b = views[..., 0], views[..., 1]
    active = a >= 0
    check((a[~active] == -1).all() and (b[~active] == -1).all())
    check((a[active] < b[active]).all() and b.max() <= len(e.ids))
    check((~active[..., 1:] | (active[..., :-1] & (a[..., 1:] > b[..., :-1]))).all())
    words = (b - a).sum(2)
    check((words <= WIDTHS).all() and cue.valid[views].all())
    cuts = views[(views > 0) & (views < len(e.ids))]
    check((e.ids[cuts] > e.ids[cuts - 1]).all())
    nested = (
        (a[:, 1:, None, :] <= a[:, :-1, :, None]) & (b[:, 1:, None, :] >= b[:, :-1, :, None])
    ).any(-1) | ~active[:, :-1]
    loss = np.column_stack([np.zeros(len(views), bool), ~nested.all(-1)])
    guard = wide.valid[views].all(axis=(-1, -2))
    check(not loss[flag["nested"]].any() and guard[flag["wide"]].all())
    promises = e.ids.searchsorted(e.cs[:, :2])
    pin = saffron.components(e, issued)
    sources = retained(views[0], views, promises)
    pointers = retained(views[0], views, pin)
    check(sources[flag["safe"]].all() and pointers[flag["pointer"]].all())
    book = visible_gold(t, e.ids)
    m = saffron.Menu.make(menu, wide, promises, pin)
    best = oracle(m, book)
    result = dict(
        words=words,
        runs=active.sum(-1),
        earlier_loss=loss,
        broken=~guard,
        passage_loss=~sources,
        pointer_loss=~pointers,
    )
    result.update(screen(views, book))
    result.update(common(views, e, issued, t, None))
    for k in ("text", "long", "both", "exact", "pair", "correct", "located"):
        z = result[k].astype(bool)
        result[k + "_gain"] = z & ~z[0]
        result[k + "_loss"] = ~z & z[0]
    check(not result["long_loss"][flag["safe"]].any())
    check(not result["exact_loss"][flag["pointer"]].any())
    check(not result["located_loss"][flag["safe"]].any())
    check(not result["correct_loss"][flag["safe"]].any())
    check((result["text"][flag["safe"] & flag["nested"]] <= best["oracle_all"]).all())
    check((result["text"][flag["safe"] & flag["nested"]].sum(1) <= best["joint_all"].sum()).all())
    return result, best, book
