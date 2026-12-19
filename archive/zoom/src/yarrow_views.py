"""Locate diagnostic sequences and decompose misses on a fixed three-level graph."""

from bisect import bisect_left

import numpy as np

from .guten import WIDTHS, check
from .yarrow import surround, variants

STAGES = ("source", "fits", "protected", "menu", "path", "selected")
WHOLE = (
    "whole",
    "whole_menu",
    "whole_path",
    "whole_selected",
    "can_nest_whole",
    "selected_all_whole",
)
FIELDS = STAGES + WHOLE


class SequenceIndex:
    """All endpoints are exact source word addresses. Never concatenate passages."""

    def __init__(self, shelf):
        self.texts = []
        for i, t in enumerate(shelf.chunks):
            addr = []
            tokens = []
            for j, word in enumerate(t.split(), int(shelf.ptr[i])):
                part = variants(word)[3]
                tokens.extend(part)
                addr.extend([j] * len(part))
            check(tokens == variants(t)[3])
            offset = np.cumsum([len(x) + 1 for x in tokens])
            self.texts.append((surround(tokens), addr, offset.tolist()))

    def matches(self, phrase):
        target = variants(phrase)[3]
        if not target:
            return []
        query = surround(target)
        results = []
        for i, (text, addr, offset) in enumerate(self.texts):
            h = text.find(query)
            while h != -1:
                k = bisect_left(offset, h + 1)
                check((not k and h == 0) or (k > 0 and offset[k - 1] == h))
                results.append((addr[k], addr[k + len(target) - 1] + 1, i))
                h = text.find(query, h + 1)
        return sorted(set(results))


def legality(g, guard):
    full = []
    for level, w in zip(g.levels, WIDTHS, strict=True):
        ok = []
        for view in level:
            check(sum(b - a for a, b in view) <= w)
            check(all(guard.close(a, b) == (a, b) for a, b in view))
            ok.append(all(guard.close(a, b, True) == (a, b) for a, b in view))
        full.append(np.asarray(ok, bool))
    return full


def validate_paths(g, index, ordered):
    check(
        index.ndim == 2
        and index.shape == (len(ordered), 3)
        and np.all(index >= 0)
        and np.all(index < g.widths)
    )
    check(ordered.dtype.kind == "b")
    for j, e in enumerate(g.edges):
        check(e[index[ordered, j], index[ordered, j + 1]].all())


def curve(g, guard, targets, index, primary, ordered):
    """Report simultaneous reachability at each width, then verify every recorded policy."""
    validate_paths(g, index, ordered)
    check(ordered[primary])
    full = legality(g, guard)
    viable = g.restrict(g.all_nodes())
    closed = g.restrict(full)
    fits = np.zeros((3, 3), bool)
    good = []
    for a, b, _ in targets:
        for j, (u, v) in enumerate(((a, b), guard.close(a, b), guard.close(a, b, True))):
            fits[j] |= v - u <= np.asarray(WIDTHS)
    screen = np.zeros((len(index), 3), bool)
    out = np.zeros((len(FIELDS), 3), bool)
    out[0] = bool(targets)
    out[1:3] = fits[:2]
    out[6] = fits[2]
    for j, level in enumerate(g.levels):
        ok = np.asarray(
            [any(u <= a < b <= v for u, v in d for a, b, _ in targets) for d in level], bool
        )
        screen[:, j] = ok[index[:, j]]
        key = index[primary, j]
        out[3:6, j] = ok.any(), (ok & viable[j]).any(), ok[key]
        out[7:11, j] = (
            (ok & full[j]).any(),
            (ok & closed[j]).any(),
            ok[key] & full[j][key],
            closed[j].any(),
        )
        good.append(full[j][key])
    out[11] = all(good)
    check((out[1:6] <= out[:5]).all())
    check((out[7:9] <= out[6:8]).all() and (out[9] <= out[7]).all())
    check((out[8] <= out[4]).all() and (out[10] == out[10, 0]).all())
    check((screen[ordered] <= out[4]).all() and (screen <= out[3]).all())
    check(np.all(screen[ordered, 1:] >= screen[ordered, :-1]))
    check(np.all(out[[4, 5, 8], 1:] >= out[[4, 5, 8], :-1]))
    return out, screen
