"""What the exact displayed evidence can force, with the answer key used for grading."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from .azalea_scope import Guard
from .guten import check


def independent(graph):
    """Exact maximum compatible subset, separating disconnected components."""
    adj = [int(x) for x in graph]
    all_bits = (1 << len(adj)) - 1
    for i, mask in enumerate(adj):
        check(mask & (1 << i) == 0 and mask & ~all_bits == 0)
        check(all((adj[j] >> i) & 1 for j in positions(mask)))

    @lru_cache(maxsize=None)
    def visit(current):
        if not current:
            return 0
        # The usual case is that there are many isolated groups.
        free = sum(1 << i for i in positions(current) if not adj[i] & current)
        if free:
            return free | visit(current ^ free)
        todo = current & -current
        reached = todo
        while todo:
            bit = todo & -todo
            new = adj[bit.bit_length() - 1] & current & ~reached
            reached |= new
            todo = (todo ^ bit) | new
        if current != reached:
            return visit(reached) | visit(current ^ reached)
        v = max(positions(current), key=lambda k: (adj[k] & current).bit_count())
        bit = 1 << v
        off = current ^ bit
        take = bit | visit(off & ~adj[v])
        drop = visit(off)
        return take if take.bit_count() >= drop.bit_count() else drop

    ans = visit(all_bits)
    visit.cache_clear()
    check(all(not (adj[i] & ans) for i in positions(ans)))
    return tuple(positions(ans))


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def ceiling(groups, keys, truth):
    """keys[i] lists observable inputs for every width required for version i."""
    unsupported = self_conflict = 0
    tables = []
    owners = defaultdict(dict)
    counts = defaultdict(Counter)
    adj = []
    for group in groups:
        if any(truth[i] < 0 for i in group):
            unsupported += 1
            continue
        required = {}
        conflict = False
        for i in group:
            y = int(truth[i])
            for w, key in enumerate(keys[i]):
                pair = w, key
                counts[pair][y] += 1
                conflict |= required.setdefault(pair, y) != y
        if conflict:
            self_conflict += 1
            continue
        j = len(tables)
        tables.append(required)
        adj.append(0)
        for key, y in required.items():
            previous = owners[key]
            for k, label in previous.items():
                if label != y:
                    adj[k] |= 1 << j
                    adj[j] |= 1 << k
            previous[j] = y
    selected = independent(adj)
    mapping = {}
    for j in selected:
        for key, y in tables[j].items():
            check(mapping.setdefault(key, y) == y)
    # Complete the policy arbitrarily. Any additional successful group contradicts optimality.
    actual = sum(
        all(mapping.get((w, key), 0) == truth[i] for i in g for w, key in enumerate(keys[i]))
        for g in groups
    )
    check(actual == len(selected))
    return dict(
        groups=len(groups),
        outside=unsupported,
        inside_conflict=self_conflict,
        external_edges=sum(mask.bit_count() for mask in adj) // 2,
        external_loss=len(tables) - len(selected),
        possible=len(selected),
        ambiguous_keys=sum(len(v) > 1 for v in counts.values()),
    )


@dataclass(frozen=True)
class Page:
    words: tuple
    units: tuple
    selected: tuple
    screens: tuple

    @classmethod
    def make(cls, item, views):
        words = tuple(item.passage.split())
        guard = Guard.make(words)
        bounds = guard.bounds.tolist()
        units = tuple(words[a:b] for a, b in zip(bounds, bounds[1:], strict=False))
        previous = set()
        for view in views:
            check(previous <= set(view.sections))
            previous = set(view.sections)
            check(
                tuple(w for i in view.sections for w in units[i])
                == tuple(w for piece in view.bits for w in piece.split())
            )
            check(view.count == sum(len(units[i]) for i in previous) <= view.limit)
        check(previous == set(range(len(units))))
        return cls(
            words, units, tuple(v.sections for v in views), tuple(v.rendered() for v in views)
        )


def absent(words, text):
    """Match literal whitespace tokens, including case and punctuation."""
    return not any(text[j : j + len(words)] == words for j in range(len(text) - len(words) + 1))


def witness(pages):
    """One bit per unordered pair. A sentence may independently witness several."""
    pairs = list(combinations(range(len(pages)), 2))
    choices = [[] for _ in pages]
    for i, page in enumerate(pages):
        for words in page.units:
            mask = 0
            for b, (x, y) in enumerate(pairs):
                if i in (x, y) and absent(words, pages[x + y - i].words):
                    mask |= 1 << b
            choices[i].append((len(words), mask))
    return pairs, choices


def minimum(choices, required):
    """For each covered pair set minimize price on one version, then bottleneck across versions."""
    scores = {0: (0, ())}
    for units in choices:
        single = {0: (0, ())}
        for i, (n, covers) in enumerate(units):
            check(n > 0 and covers >= 0)
            for have, (price, seq) in tuple(single.items()):
                code = have | (required & covers)
                offer = price + n, (*seq, i)
                single[code] = min(offer, single.get(code, offer))
        next_scores = {}
        for own, (price, seq) in single.items():
            for old, (before, plans) in scores.items():
                offer = max(before, price), (*plans, seq)
                code = old | own
                next_scores[code] = min(offer, next_scores.get(code, offer))
        scores = next_scores
    if required not in scores:
        return None, None
    target, plan = scores[required]
    cost = seen = 0
    for units, seq in zip(choices, plan, strict=True):
        check(tuple(sorted(set(seq))) == seq)
        cost = max(cost, sum(units[j][0] for j in seq))
        for j in seq:
            seen |= units[j][1]
    check(cost == target and seen & required == required)
    return target, plan


def observed(pages, choices):
    nw = len(pages[0].screens)
    out = [0] * nw
    for page, units in zip(pages, choices, strict=True):
        check(len(page.units) == len(units) and len(page.selected) == nw)
        for w, seq in enumerate(page.selected):
            for j in seq:
                out[w] |= units[j][1]
    check(all(old & new == old for old, new in zip(out, out[1:], strict=False)))
    return out


def identical(left, right, w, history):
    return (
        left.screens[: w + 1] == right.screens[: w + 1]
        if history
        else left.screens[w] == right.screens[w]
    )
