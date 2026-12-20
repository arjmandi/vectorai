"""Independent language and optimality checks."""

from itertools import product

import numpy as np
import pytest
from text_constraint import accepted, best_path, byte_alphabet, transition


def bank(pieces):
    return np.array([[-1] * 8] + [transition(u) for u in pieces], dtype="i1")


def test_utf8():
    assert sorted(byte_alphabet().values()) == list(range(256))
    oracle = bank([bytes([i]) for i in range(256)])
    rng = np.random.default_rng(40523)
    records = [
        chr(k).encode()
        for k in (0, 127, 128, 255, 2047, 2048, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF)
    ]
    records.extend(
        [
            bytes.fromhex(x)
            for x in (
                "eda080",
                "c080",
                "f4908080",
                "f0808080",
                "e09f81",
                "c0",
                "ff",
                "8080",
                "f08080",
            )
        ]
    )
    records.extend(rng.bytes(int(rng.integers(1, 7))) for _ in range(2000))
    for raw in records:
        try:
            raw.decode("utf-8")
            ok = True
        except UnicodeDecodeError:
            ok = False
        assert accepted([i + 1 for i in raw], oracle, False) == ok


def test_open_edges():
    oracle = bank([b"\x80", b"text", b"\xe2", b"\xa0", b"\xc2"])
    assert accepted([1, 1, 1, 2, 3, 4], oracle)
    assert not accepted([1, 1, 1, 1, 2, 3, 4], oracle)
    assert not accepted([2, 4, 2], oracle)
    assert accepted([5, 4, 2], oracle, False)


@pytest.mark.parametrize("opening", [True, False])
def test_dynamic_program(opening):
    vocab = [b"t", b"\xe2", b"\x80\x98", b"!", b"\xc2", b"\x80"]
    oracle = bank(vocab)
    rng = np.random.default_rng(10042)
    for _ in range(30):
        g = rng.integers(1, len(vocab) + 1, size=(4, 3))
        q = rng.random(g.shape)
        best = -np.inf
        for path in product(range(3), repeat=4):
            col = (np.arange(4), list(path))
            if accepted(g[col], oracle, opening):
                best = max(best, np.log(q[col]).sum())
        y, ok = best_path(q, g, oracle, opening)
        assert ok == np.isfinite(best)
        if ok:
            assert np.log(q[np.arange(4), y]).sum() == pytest.approx(best)
            assert accepted(g[np.arange(4), y], oracle, opening)
        else:
            assert np.array_equal(y, q.argmax(1))
