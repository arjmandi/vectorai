from collections import Counter
from itertools import product

import numpy as np
import pytest

from experiments.emphasis_judge import bm25, lcs_and_floor


def test_repeated_and_rare():
    documents = [Counter("cat"), Counter("car"), Counter("aaar"), Counter()]
    query = ["cca", "ac", "", "tx"]
    got = bm25(query, documents)
    expected = []
    for q in query:
        row = []
        for d in documents:
            w = 0.25 + 0.75 * sum(d.values()) / 2.5
            v = 0.0
            for t in set(q):
                n = sum(t in x for x in documents)
                v += np.log(5 / (n + 0.5)) * 2.2 * d[t] / (d[t] + 1.2 * w)
            row.append(v)
        expected.append(row)
    np.testing.assert_allclose(got, expected, rtol=1e-14)
    np.testing.assert_array_equal(got[0], got[1])
    assert not bm25(query, [Counter(), Counter()]).any()


def test_lower_bound():
    text = "abcabc"
    refs = ["abc", "ccc", "ca", "xyz", ""]
    for a in product([0, 1], repeat=len(text)):
        moved = "e" + "".join(ch for ch, k in zip(text, a, strict=True) if k) + "b"
        actual, floor = lcs_and_floor(moved, text, len(text) - sum(a), refs)
        assert 0 <= floor <= actual <= 1
    with pytest.raises(ValueError):
        lcs_and_floor("xy", "ab", 0, ["ab"])
