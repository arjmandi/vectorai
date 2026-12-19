import itertools
from collections import Counter

import numpy as np
import pytest

from experiments import guten_data as g


def test_split():
    assert Counter(g.SPLIT.values()) == g.COUNTS
    assert sorted(g.SPLIT) == list(range(100))


def test_arrange(tmp_path):
    d = [{"Chunk ID": 0, "Chunk": "Book\none  two."}, {"Chunk ID": 1, "Chunk": " α\tβ"}]
    q = [
        {"Question": x, "Chunk ID": y, "Answer": k}
        for x, y, k in zip(
            ("who?", "why?", "what?"), (0, 0, 1), ("bad", "no", "label"), strict=True
        )
    ]
    src = g.arrange(d, q)
    assert np.array_equal(src.breaks(), [0, 3, 5])
    dest = tmp_path / "input"
    h = g.put(src, dest)
    assert "Answer" not in dest.read_text() and "ID" not in dest.read_text()
    for seq in itertools.permutations(q):
        assert g.put(g.arrange(d, seq), dest) == h
    with pytest.raises(ValueError):
        g.arrange(d[::-1], q)
    with pytest.raises(ValueError):
        g.arrange(d, q[:1] * 2)
    with pytest.raises(ValueError):
        g.put(g.arrange(d[:1], q), dest)


def test_missing():
    with pytest.raises(ValueError):
        g.groups([])
    with pytest.raises(ValueError):
        g.arrange([], [])
