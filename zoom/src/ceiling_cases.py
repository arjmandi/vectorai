"""Repeatable finite cases. No natural-language task data."""

from random import Random

from .ceiling import Event, Q, Site


def example():
    return (
        Site(Q(2, 3), 1, (Event(Q(1, 2), Q(1, 4), 1, 1), Event(Q(1, 2), Q(3, 4), 1, 1))),
        Site(Q(1, 3), 1, (Event(Q(1, 2), 0, 1, 1), Event(Q(1, 2), 1, 1, 1))),
    )


def random_case(seed, n, m, uniform=False):
    rng = Random(seed)

    def mass(k, off=False):
        a = [rng.randrange(1, 11) for _ in range(k)]
        extra = rng.randrange(1, 3 * k + 1) if off else 0
        return [Q(z, sum(a) + extra) for z in a]

    collection = []
    for p in mass(n, seed % 3 != 0):
        pos, neg = mass(m), mass(m)
        if seed % 4 == 0 and m > 1:
            pos[-1] += pos[0]
            pos[0] = Q(0)
        if seed % 11 == 0:
            pos = neg
        prior = rng.randrange(1, 13)
        old = [rng.randrange(9) for _ in pos]
        new = [rng.randrange(9) for _ in pos]
        fee = rng.randrange(1, 7)
        data = tuple(
            Event(a, b, Q(v * prior, 32), Q(w * prior, 32))
            for a, b, v, w in zip(neg, pos, old, new, strict=True)
        )
        collection.append(Site(p, 1 if uniform else Q(fee, 3), data))
    return tuple(collection)
