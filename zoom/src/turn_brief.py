"""Construct placebo paragraphs without response information. Diagnose extractive limits."""

from collections import Counter, defaultdict, deque

import numpy as np

SHORT = (
    "Use only the supplied passages. Bracketed numbers give their original order in the book. "
    "If the evidence is insufficient, answer Unknown. Return just the requested name, object, "
    "action, list or reason. Give all requested parts. Use a short phrase, usually eight words or fewer. "
    "Keep necessary qualifications and negations. Omit the question, explanation, citations "
    "and introductory words.\n\n"
)


def replace_group(order, costs, budget, count):
    """Match the count first. At equal count minimize the shortfall under the cap."""
    budget, count = int(budget), int(count)
    if min(budget, count) < 0 or len(set(order)) != len(order):
        raise ValueError("Check count and distinct paragraphs")
    if not count:
        return ()
    if budget * count > 10000000:
        raise ValueError("Control design is intended for small word caps")
    limit = (1 << (budget + 1)) - 1
    reach = [1] + [0] * count
    parent = np.full((count + 1, budget + 1), -1, dtype=np.int32)
    for i, idx in enumerate(order):
        fee = int(costs[idx])
        if fee < 1:
            raise ValueError("Each paragraph must have a word")
        if fee > budget:
            continue
        for r in range(min(count, i + 1), 0, -1):
            delta = ((reach[r - 1] << fee) & limit) & ~reach[r]
            if not delta:
                continue
            reach[r] |= delta
            while delta:
                x = delta.bit_length() - 1
                parent[r, x] = i
                delta ^= 1 << x
        if reach[count] >> budget:
            break
    if reach[count]:
        used = reach[count].bit_length() - 1
        chosen = []
        for r in range(count, 0, -1):
            i = int(parent[r, used])
            assert i >= 0
            idx = order[i]
            used -= int(costs[idx])
            chosen.append(idx)
        assert not used and len(set(chosen)) == count
        return tuple(sorted(chosen))
    # No count match exists. Prioritize a full length match.
    possible = 1
    prior = np.full(budget + 1, -1, dtype=np.int32)
    for i, idx in enumerate(order):
        fee = int(costs[idx])
        if fee > budget:
            continue
        delta = ((possible << fee) & limit) & ~possible
        possible |= delta
        while delta:
            x = delta.bit_length() - 1
            prior[x] = i
            delta ^= 1 << x
        if possible >> budget:
            break
    chosen = []
    used = possible.bit_length() - 1
    while used:
        i = int(prior[used])
        assert i >= 0
        idx = order[i]
        chosen.append(idx)
        used -= int(costs[idx])
    return tuple(sorted(chosen))


def alternate(steps, costs, pool, seed):
    """Preserve level zero. Replace only additions with equally sized groups."""
    if not steps or set(steps[-1]) & set(pool):
        raise ValueError("Control contains an operational passage")
    rng = np.random.default_rng(seed)
    used = set()
    ids = list(steps[0])
    views = [tuple(ids)]
    logs = []
    for level in range(1, len(steps)):
        old, new = steps[level - 1 : level + 1]
        if tuple(old) != tuple(new[: len(old)]):
            raise ValueError("Initial passage removed")
        extra = new[len(old) :]
        budget = sum(int(costs[i]) for i in extra)
        order = rng.permutation([i for i in pool if i not in used]).tolist()
        emit = replace_group(order, costs, budget, len(extra))
        ids.extend(emit)
        used.update(emit)
        views.append(tuple(ids))
        logs.append(
            dict(
                level=level,
                asked=len(extra),
                found=len(emit),
                target=budget,
                issued=sum(int(costs[i]) for i in emit),
            )
        )
    return views, logs


def ceilings(paragraphs, reference):
    """Exact maximum token F1 for one contiguous phrase or arbitrary source selection."""
    if not reference:
        raise ValueError("Use a nonempty normalized answer")
    r = len(reference)
    needed = Counter(reference)
    seen = Counter()
    best = 0.0
    contains = False
    for p in paragraphs:
        seen.update(p)
        # Keep only the most recent occurrences that can still contribute to overlap.
        active = defaultdict(deque)
        for right, word in enumerate(p):
            if word not in needed:
                continue
            hits = active[word]
            hits.append(right)
            if len(hits) > needed[word]:
                hits.popleft()
            if (
                word == reference[-1]
                and right + 1 >= r
                and tuple(p[right + 1 - r : right + 1]) == tuple(reference)
            ):
                contains = True
            positions = sorted((ix for a in active.values() for ix in a), reverse=True)
            for k, left in enumerate(positions, 1):
                best = max(best, 2 * k / (r + right - left + 1))
    count = sum((seen & needed).values())
    return dict(
        words=r, exact=int(contains), span=best, bag=2 * count / (r + count), coverage=count / r
    )
