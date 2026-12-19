from fractions import Fraction as F
from random import Random

import pytest

from src.native import extension
from src.probes import (
    GRID,
    ORDERED,
    STARS,
    TURN,
    best,
    corner,
    designs,
    dot,
    eye,
    gradients,
    left,
    line,
    mm,
    norm,
    reduce,
    star,
    ternary,
    transpose,
)


@pytest.mark.parametrize("name", sorted(designs()))
def test_exact_inversion(name):
    points = designs()[name]
    a = gradients(points)
    p = left(a)
    projector = mm(p, a)
    assert mm(a, projector) == a and mm(projector, p) == p
    assert projector == transpose(projector)
    assert mm(a, p) == transpose(mm(a, p))
    expected = {"d1": 4, "d2": 8, "d3": 12, "d4": 13}.get(name, 15)
    assert len(reduce(a)[0]) == expected
    assert sum(projector[j][j] for j in range(15)) == expected
    if expected == 15:
        assert projector == eye(15)
        inv = star(STARS, True) if name == "corners" else best(a)
        assert mm(inv, a) == eye(15)
        assert norm(inv) <= norm(p)
        if name == "rational":
            assert F(7) < norm(inv) < F(15, 2)


def test_tight():
    assert norm(best(gradients(ORDERED))) == 10
    assert norm(best(gradients(GRID))) == 8
    assert norm(best(gradients(TURN))) == F(44, 3)
    assert norm(star(STARS, True)) == 4
    assert star((0, 15)) is None
    with pytest.raises(ValueError):
        best(gradients(line(4)))
    with pytest.raises(ValueError):
        star([16])
    with pytest.raises(ValueError):
        corner(-1)
    with pytest.raises(ValueError):
        ternary(81)


def test_invisible():
    # A nonzero scoring perturbation with a zero anchor.
    z = []
    for i in range(1, 16):
        a, b, c, d = corner(i)
        z.append((a - b) * (c - d))
    assert max(map(abs, z)) == 1
    assert all(not dot(w, z) for w in gradients(line(31)))
    assert any(dot(w, z) for w in gradients(TURN))


def test_integer_comparison():
    random = Random(62114)
    call = extension("probes").status
    examples = [[0, 1, 40, 80], [0, 39, 41, 80], [0, 1, 41, 78], [0, 0, 0, 0]]
    examples.extend(random.sample(range(81), 4) for _ in range(28))
    for ids in examples:
        p = [ternary(i) for i in sorted(ids)]
        chain = all(
            all(x <= y for x, y in zip(u, v, strict=True)) for u, v in zip(p, p[1:], strict=False)
        )
        a = gradients(p)
        rank = len(reduce(a)[0])
        radius = norm(best(a)) if rank == 15 else None
        for limit in [4, 8, 10, 15, 1024]:
            expected = 2 if radius is None else int(radius > limit) - int(radius < limit)
            assert tuple(call(ids, limit)) == (rank, expected, chain)


def test_measure_sign():
    assert gradients((corner(0),))[2][3] == 1
    assert gradients((corner(15),))[0][-1] == 1
    assert gradients((corner(15),))[0][-2] == -1
    with pytest.raises(ValueError):
        gradients([(0, 0, 0, 2)])
    with pytest.raises(ValueError):
        line(0)
