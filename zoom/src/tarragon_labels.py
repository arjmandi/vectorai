"""Reference-only comparisons at fixed question, answer decision, page and allowance."""

import numpy as np

from . import ginger_choose as prior
from . import tarragon_place as stage
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .chervil_field import addresses
from .fennel_labels import coverage, screen
from .ginger_labels import choices
from .ginger_read import MODES
from .guten import WIDTHS, check

PREFIX = len(prior.LABELS)
LOCAL = (*prior.LABELS, *stage.NAMES)
BLOCK = len(LOCAL)
NAMES = tuple(m + "_" + k for m in MODES for k in LOCAL)
PRIMARY = BLOCK + PREFIX + stage.TARGET
KEEP = np.tile(np.r_[prior.NESTED, stage.KEEP], 2)
DIRECT = np.tile(np.r_[prior.DIRECT, stage.DIRECT], 2)
LIMIT = np.tile(np.r_[prior.THREE, np.ones(len(stage.NAMES), bool)], 2)
WIDE = np.tile(np.r_[~prior.CUE, np.ones(len(stage.NAMES), bool)], 2)
EXTRA = np.arange(len(NAMES)) % BLOCK >= PREFIX
BASE = ("n", "text_gold", "long_gold", "short_gold")


def inspect(z, ids, wide, cue):
    check(z.shape == (BLOCK, 3, 6, 2))
    a, b = z[..., 0], z[..., 1]
    active = a >= 0
    check((a[~active] == -1).all() and (b[~active] == -1).all())
    check((a[active] < b[active]).all() and b.max() <= len(ids))
    check((~active[..., 1:] | (active[..., :-1] & (a[..., 1:] > b[..., :-1]))).all())
    words = (b - a).sum(2)
    check((words <= WIDTHS).all() and cue.valid[z].all())
    cuts = z[(z > 0) & (z < len(ids))]
    check((ids[cuts - 1] < ids[cuts]).all())
    earlier = (
        ((a[:, 1:, None, :] <= a[:, :-1, :, None]) & (b[:, 1:, None, :] >= b[:, :-1, :, None])).any(
            -1
        )
        | ~active[:, :-1]
    ).all(-1)
    check(earlier[KEEP[:BLOCK]].all())
    runs = active.sum(2)
    check((runs[LIMIT[:BLOCK]] <= 3).all())
    violations = ~wide.valid[z].all(axis=(-1, -2))
    check(not violations[WIDE[:BLOCK]].any())
    return dict(
        words=words,
        runs=runs,
        loss=np.column_stack([np.zeros(len(z)), ~earlier]),
        short=(active & (b - a <= 4)).sum(2),
        blank=words == 0,
        broken=violations,
    )


def common(z, e, issued, t, src):
    raw = issued[stage.RULE : stage.RULE + 1]
    i, j = map(int, raw[0])
    if src is None:
        p, u = addresses(e, raw)[0]
        right = p in t.long
        correct = u in t.short
        aligned = any(p == m.long and u == m.short for m in t.marks)
        long = [tuple(e.src[i, 1:3])] if i >= 0 and e.src[i, 1] < e.src[i, 2] else []
        minimal = e.unit[j] if j >= 0 else (long if j < -1 else [])
    else:
        (ps, us, _), longs, units = choices(e, src, raw)
        p, u = ps[0], us[0]
        right = p in t.parent
        correct = u in t.answer
        aligned = (p, u) in t.pairs
        long, minimal = longs[0], units[0]
    shown = coverage(z, long)
    reply = coverage(z, minimal)
    good = reply & correct
    located = shown & right
    return dict(
        given=reply,
        correct=good,
        hidden=(j != -1) & ~reply,
        literal=reply & (j >= 0),
        exact=good & (j >= 0),
        verdict=reply & (j < -1),
        right=good & (j < -1),
        offered=shown,
        located=located,
        pair=good & located & aligned,
    )


def grade(e, old, extra, issued, t, src, book, wide, cue):
    z = np.full((BLOCK, 3, 6, 2), -1, "i")
    z[:PREFIX] = old
    z[PREFIX:, :, :3] = extra
    stage.audit(extra, e.ids, wide, stage.pin(e, issued, wide))
    result = inspect(z, e.ids, wide, cue)
    result.update(screen(z, book))
    result.update(common(z, e, issued, t, src))
    for k in ("text", "long", "both", "given", "correct", "located", "pair"):
        y = result[k][KEEP[:BLOCK]]
        check((y[:, 1:] >= y[:, :-1]).all())
    check((result["exact"] <= result["text"]).all() and (result["located"] <= result["long"]).all())
    return result


def gather(title, seen, entries, decisions, views, extras, t, src=None):
    e, f = entries
    check(
        (e.j, e.shard, e.question, e.title) == (f.j, f.shard, f.question, f.title)
        and all(np.array_equal(getattr(e, k), getattr(f, k)) for k in ("ids", "bits", "src"))
    )
    if src is None:
        book = visible_gold(t, e.ids)
        count = np.array([1, bool(t.text), bool(t.long), bool(t.short)], "i")
    else:
        book = t.book
        count = np.array(
            [1, any(isinstance(a, tuple) for a in t.answer), bool(t.parent), bool(t.answer)], "i"
        )
    wide, cue = Scope.make(e.bits, "wide"), Scope.make(e.bits, "cue")
    results = [
        grade(p, old, extra, d, t, src, book, wide, cue)
        for p, old, extra, d in zip(entries, views, extras, decisions, strict=True)
    ]
    return title, seen, count, {k: np.concatenate([r[k] for r in results]) for k in results[0]}
