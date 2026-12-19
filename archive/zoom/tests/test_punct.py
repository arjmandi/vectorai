import numpy as np
import pytest

from src.guten import Shelf
from src.guten_clauses import Library, breaks
from src.native import extension
from src.punct import Packed, Stream, levels


def compare(s, rng):
    original = Library.build(s)
    plain = Stream.build(s)
    compact = Packed.build(s)
    assert np.array_equal(breaks(s), levels(s))
    for other in (plain, compact):
        ids = np.arange(s.n + 1)
        for key in ("levels", "soft", "hard"):
            a, b = getattr(original, key), getattr(other, key)
            for active in (ids, ids[::-1], ids[::3], rng.integers(0, s.n + 1, 47)):
                assert np.array_equal(a[active], b[active])
        count = len(s.left)
        for keys in (np.arange(count), rng.integers(0, count, 37), np.array([], int)):
            actual = other.sample(keys)
            if not len(keys):
                assert actual[1].shape == (0, 2)
                continue
            expected = original.sample(keys)
            for x, y in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(x, y)
    assert compact.bytes == 16 * (s.n // 64 + 1) + 8 * (s.n // 256 + 1)


@pytest.mark.parametrize(
    "n",
    (
        1,
        2,
        3,
        7,
        31,
        32,
        63,
        64,
        65,
        95,
        96,
        97,
        128,
        191,
        192,
        223,
        224,
        225,
        255,
        256,
        257,
        511,
        512,
        513,
    ),
)
def test_positions(n):
    rng = np.random.default_rng(n)
    compare(Shelf.build(["no!" if n == 1 else "none " * n]), rng)
    compare(Shelf.build(["case. " * n]), rng)
    endings = ["", ";", "?", "!”,", ",", "…»", "—", "–", "'", "』", "”", "🗺️"]
    compare(
        Shelf.build(
            ["單詞?", "row, row, row", " ".join("ǝ" + v for v in rng.choice(endings, n)), "👍"]
        ),
        rng,
    )


def test_punctuation_and_passage_resets():
    rng = np.random.default_rng(411)
    terms = [
        "a?",
        "b?!",
        "c…’",
        "d.”)",
        "e.’”»",
        "f—",
        "g:",
        "h–}",
        "i]",
        "』",
        "yy。",
        "!”",
        "z;",
        "étude,",
        "?,",
        "…",
        "🗺️",
        "x",
        "كلمة",
        "’”»",
    ]
    for _ in range(16):
        s = Shelf.build(["\n".join(rng.choice(terms, k)) for k in rng.integers(1, 270, 5)])
        compare(s, rng)


def test_invalid_geometry():
    s = Shelf.build(["x; this. is! sample...", "a b c"])
    p = Packed.build(s)
    with pytest.raises(ValueError):
        Packed.restore(s, np.zeros_like(p.bits))
    with pytest.raises(ValueError):
        Packed.restore(s, ~p.bits)
    for method in (p.sample, p.levels.__getitem__, p.soft.__getitem__):
        for bad in ([-1], [2**36], [s.n + 2], [1.0], [[0]]):
            with pytest.raises(ValueError):
                method(bad)
    v = extension("punct")
    with pytest.raises(ValueError):
        v.pack(np.array([-2, 0], "i1"))
    with pytest.raises(ValueError):
        v.levels(s.chunks, s.ptr, s.end, s.begin)
