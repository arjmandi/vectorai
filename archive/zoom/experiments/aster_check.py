"""Small worlds, exhaustive measurement subsets and independently computed costs."""

import csv
from collections import Counter
from functools import lru_cache
from random import Random

from src.anemone import inside, valid
from src.anemone_many import Partial
from src.aster import Labels, answer, flag, maximal_negative, unresolved
from src.velocity_store import ROOT, check_seals


def screen(n, rng):
    x = rng.randint(0, (1 << n) - 1)
    f = []
    a = None
    for i in range(n + 1):
        if x >> i & 1:
            if a is None:
                a = i
        elif a is not None:
            f.append((a, i))
            a = None
    return tuple(f)


def channels(n):
    obs = tuple((a, b) for a in range(n) for b in range(a + 1, n + 1))
    worlds = {}
    for s in range(1 << len(obs)):
        w = tuple(x for j, x in enumerate(obs) if s >> j & 1)
        z = sum(1 << j for j, x in enumerate(obs) if any(inside(y, x) for y in w))
        if z not in worlds:
            worlds[z] = w
    return obs, worlds


@lru_cache(maxsize=1024)
def submasks(x):
    y = x
    masks = [x]
    while y:
        y = (y - 1) & x
        masks.append(y)
    return tuple(sorted(masks, key=int.bit_count))


def min_size(candidates, alternatives):
    return next(m.bit_count() for m in submasks(candidates) if all(m & y for y in alternatives))


def trial(rng, n, obs, worlds):
    frames = tuple(screen(n, rng) for _ in range(6))
    v = Labels.make(frames)

    def code(rows):
        return flag(obs.index(r) for r in rows)

    actual = {}
    for mask in worlds:
        x = [int(bool(mask & code(f))) for f in frames]
        actual[mask] = tuple(x[j] - x[j + 3] for j in range(3))
    pairs = {x ^ y for x in worlds for y in worlds if actual[x] != actual[y]}
    everything = (1 << len(obs)) - 1
    runs = code(v.runs)
    fixed = min_size(everything, pairs)
    valid(fixed == unresolved(v.frames, 0, 0).bit_count())
    result = Counter(trials=1, runs=len(v.runs), fixed=fixed, worlds=len(worlds))
    for mask, truth in worlds.items():

        def ask(x, mask=mask):
            return (mask >> obs.index(x)) & 1

        yes = [x for x in v.runs if ask(x)]
        no = [x for x in v.runs if not ask(x)]
        for paid in (0, rng.randint(0, everything)):
            known = tuple(x for i, x in enumerate(obs) if paid >> i & 1)
            state = v.known(Partial.from_bits(known, tuple(ask(x) for x in known)))
            consistent = [x for x in worlds if not ((x ^ mask) & paid)]
            other = [mask ^ x for x in consistent if actual[x] != actual[mask]]
            valid(bool(unresolved(v.frames, *state)) == bool(other))
            if not other:
                valid(answer(v.frames, *state) == actual[mask])
            best = min_size(everything ^ paid, other)
            limited = min_size(runs & ~paid, other)
            valid(best <= limited <= fixed)
            valid(v.certificate(actual[mask], yes, no, state) == limited)
            valid(
                v.certificate(actual[mask], truth, maximal_negative([(0, n)], truth), state) == best
            )
            result.update(
                dict(states=1, free=int(not other), restricted=limited, unrestricted=best)
            )
            for method in ("first", "long", "short", "random", "separate", "balanced", "worst"):
                ans, probes = v.choose(method, ask, state, seed=502)
                valid(ans == actual[mask] and limited <= len(probes))
                valid(not paid & code(probes) and code(probes).bit_count() == len(probes))
                valid(all(x & code(probes) for x in other))
                if method != "separate":
                    valid(len(probes) <= fixed)
                result["plans"] += 1
    return result


def main():
    check_seals("ASTER-PLAN", "ASTER-CORE", "ANEMONE-CORE", "ANEMONE-MANY")
    rows = []
    for n in range(1, 5):
        rng = Random(51323 + n)
        obs, worlds = channels(n)
        z = Counter()
        for _ in range(128):
            z.update(trial(rng, n, obs, worlds))
        rows.append(dict(words=n, possible_sets=1 << len(obs), **z))
        print(rows[-1], flush=True)
    with (ROOT / "results/aster_exact.csv").open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
