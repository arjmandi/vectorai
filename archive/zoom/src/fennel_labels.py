"""Reference-only grading on closed physical source positions."""

import numpy as np

from .caraway import normalized
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .chervil_field import addresses
from .chervil_labels import tags
from .fennel import INDEX, NESTED, POLICIES, audit
from .guten import check


def coverage(z, unit):
    if not unit:
        return np.zeros(z.shape[:-2], bool)
    left, right = z[..., 0], z[..., 1]
    result = np.ones(z.shape[:-2], bool)
    for a, b in unit:
        result &= ((left <= a) & (right >= b)).any(-1)
    return result


def shared(z, unit):
    # Input comprises merged disjoint runs, both for proposal and reference.
    if not unit:
        return np.zeros(z.shape[:-2], float)
    left, right = z[..., 0], z[..., 1]
    kept = sum(np.maximum(0, np.minimum(b, right) - np.maximum(a, left)).sum(-1) for a, b in unit)
    total = sum(b - a for a, b in unit)
    check((kept <= total).all())
    return kept / total


def screen(z, book):
    text, long, pairs = book
    text_hits = {u: coverage(z, u) for u in text.values()}
    long_hit = {u: shared(z, u) for u in long.values()}

    def most(items):
        return np.maximum.reduce(list(items) + [np.zeros(z.shape[:-2])])

    full = most(text_hits.values())
    support = most(long_hit.values())
    with_answer = most(text_hits[a] * long_hit[b] for a, b in pairs)
    return dict(
        text=full, long=support == 1, fraction=support, both=with_answer == 1, context=with_answer
    )


def decisions(z, e, issued, t):
    choices = addresses(e, issued)
    short = [q for _, q in choices]
    long = [p for p, _ in choices]

    def mask(items):
        return np.array(items, bool)[INDEX, None]

    def retained(hypotheses):
        # Distinct candidate indices can map to the same words.
        result = np.zeros(z.shape[:2], bool)
        groups = {}
        for i, k in enumerate(INDEX):
            unit = hypotheses[k]
            if unit:
                groups.setdefault(unit, []).append(i)
        for unit, idx in groups.items():
            result[idx] = coverage(z[idx], unit)
        return result

    support = [
        ((int(e.src[a, 1]), int(e.src[a, 2])),) if a >= 0 and e.src[a, 2] > e.src[a, 1] else ()
        for a, _ in issued
    ]
    shown = retained(support)
    literal = retained([e.unit[k] if k >= 0 else () for _, k in issued])
    stated = mask([isinstance(x, int) for x in short]) & shown
    made = literal | stated
    good = made & mask([x in t.short for x in short])
    source = shown & mask([x in t.long for x in long])
    aligned = mask([any(m.long == a and m.short == b for m in t.marks) for a, b in choices])
    result = dict(
        given=made,
        correct=good,
        alarm=made & (not t.short),
        literal=literal,
        exact=good & literal,
        verdict=stated,
        right=good & stated,
        available=mask([x is not None for x in short]) & ~made,
        offered=shown,
        located=source,
        s_alarm=shown & (not t.long),
        pair=source & good & aligned,
    )
    return result


def score(z, e, issued, t):
    wide = Scope.make(e.bits, "wide")
    cue = Scope.make(e.bits, "cue")
    used, runs, kept, broken = audit(z, e.ids, wide, cue)
    # Cue safety is already asserted by audit. Count, rather than hide, violations of
    # the wider closure among policies run with the narrower rule.
    g = screen(z, visible_gold(t, e.ids))
    g.update(decisions(z, e, issued, t))
    for k in ("text", "long", "both", "context", "fraction", "given", "correct", "located", "pair"):
        check((g[k][NESTED, 1:] >= g[k][NESTED, :-1]).all(), k)
    check((g["exact"] <= g["text"]).all() and (g["located"] <= g["long"]).all())
    g.update(
        words=used,
        runs=runs,
        blank=used == 0,
        loss=np.column_stack([np.zeros(len(kept)), ~kept]),
        cue_break=np.zeros_like(used),
        wide_break=broken,
    )
    return g


def gather(which, stream, views, issued):
    from time import perf_counter as clock

    start = clock()
    order = []
    outputs = []
    sums = {}
    fields = ("text", "given", "correct")
    for nr, (e, z, d, row) in enumerate(zip(stream, views, issued, tags(which), strict=True)):
        shard, j, title, seen, t = row
        check((e.shard, e.j, normalized(e.title)) == (shard, j, title))
        g = score(z, e, d, t)
        if nr == 0:
            cols = list(g)
        out = np.stack([g[k] for k in cols])
        base = np.asarray([1, bool(t.text), bool(t.long), bool(t.short)], "i")
        for key in (which, "familiar" if seen else "other") if which == "eval" else (which,):
            if key not in sums:
                sums[key] = np.zeros_like(out)
            sums[key] += out
        order.append((title, seen))
        outputs.append(np.r_[base, np.stack([g[k] for k in fields]).ravel().astype("i")])
        if (nr + 1) % 500 == 0:
            print(which, nr + 1, round(clock() - start, 3), flush=True)
    check(len(order) == len(views) and len(POLICIES) == views.shape[1])
    return np.array(cols), sums, order, np.stack(outputs)
