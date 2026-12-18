"""Independent enumeration of histories, viable answers and all six-screen continuations."""

import sys
from functools import lru_cache
from random import Random

from src.aster import flag
from src.crocus import UNITS, Evidence, actual, maxima, valid
from src.crocus_orders import OUTCOMES, signature
from src.native import extension
from src.velocity_store import check_seals
from src.zinnia import MENUS, Planner, candidates

from .common import write
from .crocus_check import finite
from .rooted_data import tab


def check_page(length, breaks, n):
    runs, worlds, _, probes, screens = finite(length, breaks)
    seed = 782901 + length
    rng = Random(seed)
    actions = tuple(maxima(q) for q in probes if q)
    truth, forecasts, histories, checks, branches, changes, zero = 0, 0, 0, 0, 0, 0, 0
    compute = extension("zinnia").decisions
    for _ in range(n):
        frames = tuple(maxima(rng.choice(screens)) for _ in range(6))
        atoms = tuple((a, b, rng.randrange(1, 20)) for a, b in runs if rng.random() < 0.75)
        z = tuple(signature(frames, t) for t in worlds)
        prior = [x for a, b, x in atoms]
        point = [((a, b),) for a, b, _x in atoms]
        decision = Planner(frames, atoms)
        answer = {}

        @lru_cache(None)
        def brute(live, alive, z=z, frames=frames, point=point, prior=prior):
            nonlocal forecasts
            forecasts += 1
            if len({OUTCOMES[z[j]] for j in live}) == 1:
                return ((0, 0, -1),) * 3
            options = [[] for _ in UNITS]
            for j, f in enumerate(frames):
                a = tuple(i for i in live if actual(worlds[i], f))
                b = tuple(i for i in live if not actual(worlds[i], f))
                if not a or not b:
                    continue
                g = tuple(i for i in alive if actual(point[i], f))
                h = tuple(i for i in alive if not actual(point[i], f))
                s = brute(a, g)
                t = brute(b, h)
                # Retain exactly those physical pieces possible in an enumerated world.
                v = len(
                    {
                        k
                        for piece in f
                        if any(actual(worlds[i], (piece,)) for i in live)
                        for k in range(*piece)
                    }
                )
                valid(v)
                for col, price in enumerate((1, v, v + 64)):
                    options[col].append(
                        (
                            s[col][0] + t[col][0] + price * sum(prior[i] for i in alive),
                            s[col][1] + t[col][1] + price * len({z[i] for i in live}),
                            j,
                        )
                    )
            return tuple(min(x) for x in options)

        for t, physical in enumerate(worlds):
            truth += 1
            for name in MENUS:
                for h in range(3):
                    visit, stats = decision.run(
                        name, h, lambda q, physical=physical: actual(physical, q)
                    )
                    valid(visit.delta == OUTCOMES[z[t]])
                    answer[name, h, t] = visit.prices[h]
                    changes += stats["changes"]
            observed = Evidence()
            live = tuple(range(len(worlds)))
            alive = tuple(range(len(point)))
            for trial in (None, *rng.sample(actions, 3)):
                if trial is not None:
                    bit = actual(physical, trial)
                    observed = observed.add(trial, bit)
                    live = tuple(i for i in live if actual(worlds[i], trial) == bit)
                    alive = tuple(i for i in alive if actual(point[i], trial) == bit)
                candidates_now = candidates(observed, frames)
                histories += 1
                menu = tuple(candidates_now)
                w, m, paid, ties, j, lines = compute(
                    frames, observed.clauses, observed.negative, menu, atoms
                )
                valid(w == flag(z[i] for i in live) and m == sum(prior[i] for i in alive))
                zero += int(m == 0)
                valid(tuple(zip(paid, ties, j, strict=True)) == brute(live, alive))
                for q, (a, b, hit, values) in zip(menu, lines, strict=True):
                    checks += 1
                    width = len({e for u, v in q for e in range(u, v)})
                    scores = [m, m * width, m * (width + 64)]
                    for bit, mask, weight in ((True, a, hit), (False, b, m - hit)):
                        branches += 1
                        l2 = tuple(i for i in live if actual(worlds[i], q) == bit)
                        a2 = tuple(i for i in alive if actual(point[i], q) == bit)
                        valid(mask == flag(z[i] for i in l2) and mask)
                        valid(weight == sum(prior[i] for i in a2))
                        for h, (v, _, _) in enumerate(brute(l2, a2)):
                            scores[h] += v
                    valid(scores == values)
        for h in range(3):
            rates = {}
            for name in MENUS:
                rates[name] = sum(
                    prior[i] * answer[name, h, worlds.index(item)] for i, item in enumerate(point)
                )
                valid(rates[name] <= rates["screen"])
            valid(rates["full"] <= rates["first"])
    return dict(
        words=length,
        pages=len(breaks) + 1,
        seed=seed,
        instances=n,
        worlds=truth,
        histories=histories,
        empty=zero,
        questions=checks,
        branches=branches,
        continuations=forecasts,
        changes=changes,
    )


def main(action):
    check_seals("CROCUS-CORE", "CROCUS-ORDER-CODE", "ZINNIA-PLAN", "ZINNIA-CORE")
    valid(action in ("export", "verify"))
    rows = []
    for args in ((3, (), 250), (4, (2,), 240), (4, (), 90)):
        rows.append(check_page(*args))
        print(rows[-1], flush=True)
    if action == "export":
        write("zinnia_exact", rows)
    for a, b in zip(tab("zinnia_exact"), rows, strict=True):
        valid(a == {k: str(v) for k, v in b.items()})


if __name__ == "__main__":
    main(sys.argv[1])
