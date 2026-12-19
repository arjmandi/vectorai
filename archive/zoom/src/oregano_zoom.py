"""Verify every physical screen and measure complete answers after interval commitment."""

import numpy as np

from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .chervil import original_spans
from .guten import check
from .oregano import ARMS
from .oregano_answer import COLUMNS, RULES
from .oregano_display import CONDITIONS, GUARDS, LIMITS, MENU, NAMES, UNIFORM
from .oregano_place import audit, included, pin

MEASURES = ("text", "support", "both", "located", "delivered", "correct")
COSTS = ("words", "runs", "partial_path", "empty")


def complete(runs, options):
    x = np.zeros(runs.shape[:-2], bool)
    for q in options:
        if q:
            x |= included(runs, q)
    return x


def targets(runs, truth, ids):
    texts, longs, pairs = visible_gold(truth, ids)
    text = complete(runs, texts.values())
    support = complete(runs, longs.values())
    both = complete(runs, [tuple(s) + tuple(t) for s, t in pairs])
    check((both <= text).all() and (both <= support).all())
    return text, support, both


def position(p, truth, screen, d, threshold, i):
    runs, summary, _ = screen
    check(runs.shape == (len(NAMES), 3, 3, 2) and tuple(COLUMNS) == tuple(d["columns"]))
    text, support, both = targets(runs, truth, p.ids)
    located, delivered, correct = np.zeros((3, len(NAMES), 3), bool)
    costs = np.zeros((len(NAMES), 3, len(COSTS)), "i")
    scopes = {k: Scope.make(p.bits, k) for k in set(GUARDS)}
    for arm in range(len(ARMS)):
        j = arm * len(RULES)
        n = d["sizes"][i, j]
        unit = tuple(map(tuple, d["word"][i, j, :n]))
        answer = tuple(map(tuple, d["source"][i, j, :n]))
        issued = bool(n and d["scores"][i, j, 0] >= threshold[j, 0])
        if n:
            check(
                answer == original_spans(p.ids, unit)
                and np.array_equal(p.ids.searchsorted(answer), unit)
            )
        for h, guard in enumerate(GUARDS):
            begin = (arm * len(CONDITIONS) + h) * len(MENU)
            use = slice(begin, begin + len(MENU))
            x = runs[use]
            s = scopes[guard]
            required = pin(s, unit, LIMITS[h]) if h != 1 else []
            check(
                np.array_equal(
                    summary[arm, h, :3],
                    [bool(unit), bool(required), bool(unit) and not required and h != 1],
                )
            )
            words, count, ok = audit(x, p.ids, s, UNIFORM, [(required, np.arange(len(x)))])
            check((count <= LIMITS[h]).all())
            costs[use, :, 0] = words
            costs[use, :, 1] = count
            costs[use, 1:, 2] = ~ok
            costs[use, :, 3] = words == 0
            if unit:
                visible = included(x, unit)
                located[use] = visible
                if issued:
                    delivered[use] = visible
                    if answer in truth.text:
                        correct[use] = visible
            check(not required or located[use].all())
    check((correct <= text).all() and (correct <= delivered).all() and (delivered <= located).all())
    measures = np.stack((text, support, both, located, delivered, correct))
    nested = np.tile(UNIFORM, len(CONDITIONS) * len(ARMS))
    check((np.diff(measures[:, nested].astype("i"), axis=2) >= 0).all())
    return measures, costs
