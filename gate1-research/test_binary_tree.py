import math
from itertools import product

import pytest
from binary_tree import Tree, decode, encode


def joint(bits, depth):
    seq = [((0,) * depth + bits[:i], b) for i, b in enumerate(bits)]

    def recurse(items, d):
        a, b = 0, 0
        kt = 1.0
        for _hist, bit in items:
            kt *= ((b if bit else a) + 0.5) / (a + b + 1)
            if bit:
                b += 1
            else:
                a += 1
        if d == depth:
            return kt
        return 0.5 * kt + 0.5 * math.prod(
            recurse([(h, z) for h, z in items if h[-1 - d] == k], d + 1) for k in (0, 1)
        )

    return recurse(seq, 0)


@pytest.mark.parametrize("depth", [0, 1, 2, 4])
def test_tree(depth):
    total = 0.0
    for bits in product(range(2), repeat=6):
        m = Tree(depth)
        score = 1.0
        for b in bits:
            p = m.predict()
            score *= p if b else 1 - p
            m.feed(b)
        total += score
        assert score == pytest.approx(joint(bits, depth), abs=1.0e-14)
        assert score == pytest.approx(math.exp(m.nodes[1].mix), abs=1.0e-14)
    assert total == pytest.approx(1.0, abs=1.0e-14)


@pytest.mark.parametrize("depth", [0, 4, 8, 16])
def test_round_trip(depth):
    for data in [b"", b"\x00" * 80, b"\xff" * 70, bytes(range(120)), b"abc" * 24]:
        pkt = encode(data, depth)
        assert decode(pkt, depth, len(data)) == data
        with pytest.raises(ValueError):
            decode(pkt + bytes(1), depth, len(data))
