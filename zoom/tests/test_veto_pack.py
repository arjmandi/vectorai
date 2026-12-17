import numpy as np
import pytest

from experiments.veto_inputs import book_coordinates
from experiments.veto_pack import decode, encode
from src.guten import Shelf


@pytest.mark.parametrize("rate", [0, 0.01, 0.07, 0.5, 1.0])
def test_boundary_bits_restore_all_library_pairs(rate):
    rng = np.random.default_rng(42)
    chunks = [
        " ".join("a." if u < rate else "b" for u in rng.random(n))
        for n in (1, 47, 95, 96, 97, 354, 521, 576)
    ]
    shelf = Shelf.build(chunks)
    z = book_coordinates(shelf, shelf.left, shelf.right)
    ptr = np.r_[0, np.cumsum(z["count"])]
    width = shelf.right - shelf.left
    bits = encode(z["extent"], ptr, width)
    p, e = decode(bits, width)
    assert np.array_equal(ptr, p) and np.array_equal(z["extent"], e)
    assert bits.nbytes == 40 * len(width)
    if rate == 1:
        assert e.min() == -111 and e.max() == 208


def test_core_pair_does_not_create_new_punctuation():
    z = np.array([[-3, 7], [0, 96], [7, 102]], "i2")
    # Combining -3 and 102 is also legal for the same core.
    z = np.insert(z, 1, [-3, 102], axis=0)
    bits = encode(z, np.array([0, 4]), np.array([96]))
    assert np.flatnonzero(np.unpackbits(bits)).tolist() == [108, 118, 213]
    p, e = decode(bits, np.array([96]))
    assert p.tolist() == [0, 4] and np.array_equal(e, z)
