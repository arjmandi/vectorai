from random import Random

import numpy as np

from src.anemone import inside
from src.aster import Labels, flag
from src.violet import PRICES, Reader, payment, signatures


def test_signatures_longer_than_machine_word():
    x = [(i, i + 2) for i in range(100)]
    p = signatures(x, np.array([[91, 92], [91, 92], [2, 4], [2, 5]]), np.array([2, 4, 8, 7]))
    assert p == {(1 << 90) | (1 << 91): 6, 4: 8, 0: 7}


def test_broken_prior_never_decides_a_grade():
    a = Labels.make((((0, 2),), ((0, 3),), ((4, 5),), ((4, 5),)))
    r = Reader(a, {0: 1}, 44)
    out = r.run("calls", lambda x: True)
    assert out.delta == (0, 0) and out.exhausted and out.rest > 0
    assert out.forecast <= out.base


def verify(v, mass, seed):
    r = Reader(v, mass, seed)
    billing = dict.fromkeys(PRICES, 0)
    for z, w in mass.items():

        def ask(x, z=z):
            return bool(z >> v.runs.index(x) & 1)

        for tag, price in PRICES.items():
            reply = r.run(tag, ask)
            billing[tag] += w * payment((len(reply.probes), reply.words), price)
            assert not reply.exhausted
    for tag, price in PRICES.items():
        if r.needed((0, 0)):
            j, roll, base = r.plan((0, 0), price)
            assert billing[tag] <= roll <= base
        else:
            assert billing[tag] == 0


def test_exhaustive_worlds():
    rng = Random(882)
    spans = [(a, b) for a in range(4) for b in range(a + 1, 5)]
    for _ in range(12):

        def draw(rng=rng):
            return tuple((j, j + 1) for j in range(4) if rng.random() < 0.4)

        frames = tuple(draw() for i in range(6))
        v = Labels.make(frames)
        prior = signatures(v.runs, np.array(spans), np.arange(1, 11))
        verify(v, prior, 12)
        r = Reader(v, prior, 12)
        seen = set()
        for mask in range(1 << len(spans)):
            positions = tuple(y for j, y in enumerate(spans) if mask >> j & 1)

            def ask(x, positions=positions):
                return any(inside(y, x) for y in positions)

            code = flag(i for i, x in enumerate(v.runs) if ask(x))
            if code in seen:
                continue
            seen.add(code)
            grades = [int(any(ask(x) for x in f)) for f in frames]
            target = tuple(grade - grades[i + 3] for i, grade in enumerate(grades[:3]))
            for tag in PRICES:
                z = r.run(tag, ask)
                assert z.delta == target
