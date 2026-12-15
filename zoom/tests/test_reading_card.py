import itertools

import numpy as np
import pytest

from src.reading_card import Card, _decode, _encode, pack


@pytest.mark.parametrize("seed", range(56))
def test_round_trip(seed):
    rng = np.random.default_rng(seed)
    n = 214
    words = [
        str(w)
        for w in rng.choice(["📘", "juge", "bleu", "Einführung", "học", "Sätze.", "مطالعه"], size=n)
    ]
    text = " ".join(words)
    positions = np.r_[0, np.cumsum([len(x) + 1 for x in words])]
    unlock = rng.integers(0, 6, size=n)
    unlock[:128] = np.maximum(unlock[:128], 2)
    if (unlock < 2).sum() > 112 or (unlock == 0).sum() > 48:
        unlock[:180] = 2
    expected = [tuple(w for j, w in enumerate(words) if unlock[j] <= level) for level in range(3)]
    layers = []
    for level in range(3):
        diff = np.diff(np.r_[0, (unlock <= level).astype(int), 0])
        layers.append(
            [
                (int(positions[a]), int(positions[b] - 1))
                for a, b in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1), strict=True)
            ]
        )
    raw = pack(text, layers)
    reader = Card.open(text, raw)
    assert pack(text, reader.layers) == raw
    for i in range(3):
        assert (
            tuple(itertools.chain.from_iterable(s.split() for s in reader.view(i))) == expected[i]
        )
        assert reader.display(i).count("[…]") == max(0, len(layers[i]) - 1)
    with pytest.raises(ValueError):
        Card.open(text + " ", raw)
    with pytest.raises(ValueError):
        reader.view(3)
    bad = bytearray(raw)
    bad[int(rng.integers(len(bad)))] ^= 4
    with pytest.raises(ValueError):
        Card.open(text, bytes(bad))
    with pytest.raises(ValueError):
        Card.open(text, raw[:-1])


def test_defensive():
    for value in (0, 1, 127, 128, 16000, 1 << 23, (1 << 32) - 1):
        assert _decode(_encode(value), 0) == (value, len(_encode(value)))
    for raw in (bytes([128] * 6), b"", bytes([128, 0]), bytes([255, 255, 255, 255, 127])):
        with pytest.raises(ValueError):
            _decode(raw, 0)
    for layers in (
        [],
        [[(0, 1)], [], []],
        [[], [], [(0, 5)]],
        [[], [], [(0, 2)]],
        [[], [], [(2, 3), (0, 1)]],
    ):
        with pytest.raises(ValueError):
            pack("a b", layers)
    with pytest.raises(ValueError):
        pack(" ".join(["a"] * 50), [[(0, 99)]] * 3)
