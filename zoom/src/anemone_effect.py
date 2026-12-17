"""Summarize six binary observations using one common unknown location."""

from functools import lru_cache

from .anemone import patterns, valid

LEVELS = ("48", "112", "224", "mean")
STATES = tuple(tuple((i >> j) & 1 for j in range(6)) for i in range(64))


def scores(mask):
    a = STATES[mask][:3]
    b = STATES[mask][3:]
    return a + (sum(a),), b + (sum(b),)


@lru_cache(maxsize=16384)
def bound(outcomes):
    possible = [scores(x) for x in outcomes]
    rows = []
    for k in range(4):
        mine = [a[k] for a, b in possible]
        other = [b[k] for a, b in possible]
        delta = [a - b for a, b in zip(mine, other, strict=True)]
        left = min(delta)
        right = max(delta)
        low = min(mine) - max(other)
        high = max(mine) - min(other)
        valid(low <= left <= right <= high)
        rows.append(
            dict(
                left=left,
                right=right,
                low=low,
                high=high,
                exact=int(left == right),
                strict=int(left > low or right < high),
                unlocked=int(left == right and low < high),
                both=int(left < 0 < right),
                nonnegative=int(left >= 0),
                nonpositive=int(right <= 0),
                certain_gain=int(left > 0),
                certain_loss=int(right < 0),
                free=int(low == high),
            )
        )
    return rows


def compare(spec, frames, actual, repeats):
    extra = spec.many(frames)
    valid(actual in extra)
    mine, other = scores(actual)
    simple = extra if repeats else patterns(spec.single(), frames)
    valid(actual in simple and simple <= extra)
    for mode, cases in (("flagged", simple), ("any", extra)):
        rows = bound(tuple(sorted(cases)))
        for k, r in enumerate(rows):
            truth = mine[k] - other[k]
            valid(r["left"] <= truth <= r["right"])
            lft = sum(z["left"] for z in rows[:3]) if k == 3 else r["left"]
            rgt = sum(z["right"] for z in rows[:3]) if k == 3 else r["right"]
            valid(lft <= r["left"] <= r["right"] <= rgt)
            yield (
                (mode, LEVELS[k]),
                dict(
                    questions=1,
                    mine=mine[k],
                    other=other[k],
                    true=truth,
                    repeated=int(repeats),
                    **r,
                    separate_low=lft,
                    separate_high=rgt,
                    shared=int(lft < r["left"] or rgt > r["right"]),
                ),
            )
