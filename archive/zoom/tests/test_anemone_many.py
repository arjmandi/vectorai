from collections import defaultdict
from random import Random

import pytest

from src.anemone import patterns
from src.anemone_many import Grid, Partial


def test_incompatible_answers():
    z = Partial.from_bits([(0, 3), (4, 6)], [True, True])
    with pytest.raises(ValueError):
        z.single()
    with pytest.raises(ValueError):
        Partial.from_bits([(0, 3), (0, 4)], [True, False])
    with pytest.raises(ValueError):
        Grid((0, 3, 7), 2).hull((2, 6))
    with pytest.raises(ValueError):
        Grid((0, 3, 7), 2).complete([(0, 1), (3, 4)]).single()


def test_positive_run_forces_other_frames():
    z = Partial.from_bits([(0, 4), (1, 3)], [True, False])
    f = [[(0, 1)], [(3, 4)], [(0, 1), (3, 4)], [(0, 4)], [(1, 3)]]
    assert z.many(f) == {8, 13, 14, 15}
    assert patterns(z.single(), f) == {8, 13, 14}


def power(xs):
    return [tuple(x for j, x in enumerate(xs) if m & (1 << j)) for m in range(1 << len(xs))]


def brute(xs, frames):
    return tuple(any(a <= u and v <= b for a, b in f for u, v in xs) for f in frames)


def mask(xs, frames):
    return sum(int(z) << j for j, z in enumerate(brute(xs, frames)))


def test_all_sets_of_occurrences_on_partial_grids():
    rng = Random(577)
    poss = [(a, b) for a in range(4) for b in range(a + 1, 5)]
    sets = power(poss)
    for _ in range(40):
        obs = rng.sample(poss, rng.randint(0, len(poss)))
        frames = [rng.sample(poss, rng.randrange(4)) for i in range(6)]
        allcases = defaultdict(set)
        single = defaultdict(set)
        for xs in sets:
            bits = brute(xs, [[x] for x in obs])
            flags = mask(xs, frames)
            allcases[bits].add(flags)
            if len(xs) <= 1:
                single[bits].add(flags)
        for k, r in allcases.items():
            z = Partial.from_bits(obs, k)
            assert z.many(frames) == r
            if k in single:
                assert patterns(z.single(), frames) == single[k]
            else:
                with pytest.raises(ValueError):
                    z.single()


def test_complete_compression_keeps_actual_observations():
    ptr = (0, 3, 5)
    poss = [
        (a, b)
        for p, q in zip(ptr, ptr[1:], strict=False)
        for a in range(p, q)
        for b in range(a + 1, q + 1)
    ]
    samples = power(poss)
    frames = [[(1, 2)], [(1, 3), (3, 4)], [(0, 1), (3, 5)], [(0, 3), (3, 5)]]
    for step in (0, 1, 2, 3, 4):
        grid = Grid(ptr, step)
        full = [x for x in poss if grid.hull(x) == x]
        assert grid.cost()[1] == len(full)
        groups = defaultdict(set)
        single = defaultdict(set)
        for xs in samples:
            z = grid.complete(xs)
            bits = brute(xs, [[x] for x in full])
            assert tuple(any(u <= a and b <= v for a, b in z.hit) for u, v in full) == bits
            groups[z].add(mask(xs, frames))
            if len(xs) <= 1:
                single[z].add(mask(xs, frames))
        for z, r in groups.items():
            assert z.many(frames) == r
            if z in single:
                assert patterns(z.single(), frames) == single[z]
