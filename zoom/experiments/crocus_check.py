"""Independent finite worlds and minimum separating tests for exact verification."""

from functools import lru_cache
from itertools import combinations
from random import Random

from src.crocus import Evidence, maxima, minimum, valid
from src.velocity_store import check_seals

from .common import write


def finite(size, breaks=()):
    page = (0, *breaks, size)
    runs = [
        (a, b)
        for u, v in zip(page, page[1:], strict=False)
        for a, b in combinations(range(u, v + 1), 2)
    ]

    def cost(query):
        return len({i for a, b in query for i in range(a, b)})

    def reply(truth, query):
        return any(a <= lft and rgt <= b for lft, rgt in truth for a, b in query)

    worlds = {}
    queries = {}
    for mask in range(1 << len(runs)):
        seq = tuple(x for j, x in enumerate(runs) if mask >> j & 1)
        possible = tuple(reply(seq, (q,)) for q in runs)
        if possible not in worlds:
            worlds[possible] = seq
        test = tuple(reply((q,), seq) for q in runs)
        if test not in queries or len(seq) < len(queries[test]):
            queries[test] = seq
    supports = tuple(worlds.values())
    states = (1 << len(supports)) - 1
    probes = {
        q: (cost(q), sum(int(reply(w, q)) << i for i, w in enumerate(supports)))
        for q in queries.values()
    }
    valid(len(probes) == len(set(t for _, t in probes.values())))
    screens = tuple(q for q, (n, v) in probes.items() if not q or sum(b - a for a, b in q) == n)
    valid(() in screens)
    return runs, supports, states, probes, screens


def splitter(index, allowed, states):
    tests = {(states ^ t if t >> index & 1 else t): w for w, t in allowed}

    @lru_cache(None)
    def solve(unresolved):
        if not unresolved:
            return (0, 0, 0)
        first = unresolved & -unresolved
        available = [
            (solve(unresolved & ~mask), width) for mask, width in tests.items() if mask & first
        ]
        return (
            min(r[0] + 1 for r, w in available),
            min(r[1] + w for r, w in available),
            min(r[2] + 64 + w for r, w in available),
        )

    return solve


def test_suite(size, breaks, limit, n, seed):
    rng = Random(seed)
    runs, supports, states, probes, screens = finite(size, breaks)
    allowed = {q: v for q, v in probes.items() if v[0] <= limit and q}
    screen = [s for s in screens if not s or max(b - a for a, b in s) <= limit]
    solve = [splitter(i, allowed.values(), states) for i in range(len(supports))]
    trials = worlds = hinted = overlap = unknown = zero = positive = 0
    for _ in range(n):
        frames = tuple(rng.choice(screen) for _ in range(6))
        outcomes = {}
        for i in range(len(supports)):
            flags = [(probes[f][1] >> i) & 1 for f in frames]
            target = tuple(flags[j] - flags[j + 3] for j in range(3))
            outcomes[target] = outcomes.get(target, 0) | (1 << i)
        trials += 1
        for bit, group in outcomes.items():
            for i, truth in enumerate(supports):
                if not group >> i & 1:
                    continue
                answer = solve[i](states ^ group)
                lower = minimum(frames, truth, bit, limit)
                valid(answer == lower)
                worlds += 1
                zero += int(lower[0] == 0)
                positive += int(any(bit))
                # Test consistency and completeness after arbitrary probes.
                state = Evidence()
                live = states
                for query in rng.sample(list(allowed), min(len(allowed), 4)):
                    w, z = allowed[query]
                    flag = bool(z >> i & 1)
                    if sum(b - a for a, b in query) > w:
                        overlap += 1
                    state = state.add(maxima(query), flag)
                    live &= z if flag else states ^ z
                    actual, needed, _ = state.needs(frames)
                    possible = [k for k, m in outcomes.items() if m & live]
                    valid(possible)
                    implied = tuple(
                        bit[j] if all(r[j] == bit[j] for r in possible) else None for j in range(3)
                    )
                    valid(implied == actual and bool(needed) == (len(possible) > 1))
                    unknown += bool(needed)
                    hinted += 1
    return dict(
        words=size,
        pages=len(breaks) + 1,
        cap=limit,
        seed=seed,
        atoms=len(runs),
        supports=len(supports),
        inquiries=len(allowed),
        trials=trials,
        worlds=worlds,
        zero=zero,
        nonzero=positive,
        transcripts=hinted,
        unresolved=unknown,
        overlapping=overlap,
    )


def main():
    check_seals("CROCUS-PLAN", "CROCUS-CORE", "ASTER-CORE", "ANEMONE-CORE")
    rows = []
    for n in range(1, 5):
        for cuts in ((), (n // 2,)) if n > 1 else ((),):
            for cap in range(1, n + 1):
                row = test_suite(n, cuts, cap, 96, 99231 + len(rows))
                print(n, cuts, cap, row["worlds"], row["transcripts"], flush=True)
                rows.append(row)
    write("crocus_exact", rows)
    print(
        "verified", len(rows), sum(r["worlds"] for r in rows), sum(r["transcripts"] for r in rows)
    )


if __name__ == "__main__":
    main()
