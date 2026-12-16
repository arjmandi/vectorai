from functools import lru_cache

import pytest

from src.stable_tail import Schedule, Threshold


@lru_cache(maxsize=None)
def partitions(n, low, high):
    if n == 0:
        return ((),)
    return tuple(
        (k, *rest) for k in range(low, min(n, high) + 1) for rest in partitions(n - k, low, high)
    )


def canonical(n, minimum, cap):
    sizes = [cap] * (n // cap)
    if n % cap:
        sizes.append(n % cap)
    if sizes and sizes[-1] < minimum:
        return n - sizes[-1], (sizes[-1],)
    return n, ()


def enumerate_plans(p, n, c, minimum, cap):
    prior, _ = canonical(p, minimum, cap)
    current, last = canonical(n, minimum, cap)
    for k in range(c + 1):
        if k >= n or k > prior or k > current:
            continue
        for seq in partitions(current - k, minimum, cap):
            yield k, (*seq, *last)


@pytest.mark.parametrize("cap", range(1, 10))
def test_exhaustive(cap):
    for minimum in range(1, (cap + 1) // 2 + 1):
        t = Threshold(cap, minimum)
        for p in range(12):
            for n in range(1, 12):
                for c in range(min(n, p) + 1):
                    legal = list(enumerate_plans(p, n, c, minimum, cap))
                    plan = t.plan(p, n, c)
                    assert (plan.keep, plan.sizes) in legal
                    assert plan.keep == max(k for k, _ in legal)
                    assert len(plan.ends) == min(len(seq) for _, seq in legal)
                    assert plan.tokens == sum(plan.sizes)
                    assert plan.pairs == sum(range(plan.keep + 1, n + 1))


@pytest.mark.parametrize("minimum", (1, 2, 6, 9, 10, 16, 32, 128, 256))
def test_boundary_cases(minimum):
    t = Threshold(512, minimum)
    for previous in (0, 1, 16, 511, 512, 513, 520, 777, 1023, 1024, 1028, 2000):
        for n in (
            1,
            9,
            10,
            24,
            64,
            511,
            512,
            513,
            519,
            520,
            521,
            522,
            777,
            1025,
            1536,
            1542,
            10000,
        ):
            for shared in (0, min(n, previous), min(n - 1, previous), min(n // 2, previous)):
                z = t.plan(previous, n, shared)
                assert z.ends[-1] == n and 0 <= z.keep <= min(n - 1, shared)
                assert min(n - 1, shared) - z.keep <= 2 * (minimum - 1)


def test_online_residual():
    t = Threshold()
    assert t.plan(823, 1542, 780) == Schedule(780, (1292, 1536, 1542), 780, 6)
    short = t.plan(1542, 1542, 1542)
    assert short.keep == 1536 and short.sizes == (6,)
    assert t.next("ABC", "ABC") == Schedule(0, (3,), 3, 3)
    assert t.next("A" * 1000 + "B", "A" * 2012).keep == 1000
    assert t.plan(780, 1298, 780).sizes == (508, 10)
    assert t.plan(512, 520, 512).sizes == (8,)
    assert t.plan(512, 518, 512).tail == 6
    assert t.plan(512, 522, 512).tail == 0
    assert t.plan(520, 819, 515).keep == 512


def test_rejections():
    for low, cap in ((0, 1), (3, 4), (1, 0)):
        with pytest.raises(ValueError):
            Threshold(cap, low)
    t = Threshold()
    for inputs in ((0, 0, 0), (1, 2, 2), (4, 1, -1), (2, 3.0, 1)):
        with pytest.raises(ValueError):
            t.plan(*inputs)
    with pytest.raises(ValueError):
        t.verify(Schedule(0, (512, 517, 600), 0, 0), 0)
    with pytest.raises(ValueError):
        t.verify(Schedule(0, (520,), 0, 8), 0)
