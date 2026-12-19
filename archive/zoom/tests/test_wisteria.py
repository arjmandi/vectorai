import re
from string import punctuation

import numpy as np
import pytest

from src.wisteria import contexts, direct, make_prefix, measure, normalize, ordered, reference


def enc(s):
    return s.encode("utf8")


def dec(ids):
    return bytes(ids).decode("utf8", errors="replace")


def test_first_char_utf8_and_boundaries():
    p = ordered(["At", "ö", "€"], [0, 0, 1, 2])
    a = list(contexts(p, enc, dec, tuple(range(1, 13))))
    assert a == [direct(p, enc, dec, k) for k in range(1, 13)]
    assert [x.tokens for x in a] == list(range(1, 12)) + [11]
    assert [i + 1 for i, x in enumerate(a) if x.cut] == [5, 9, 10]
    assert a[4].pieces == ("At",) and not a[5].extension(a[4])
    assert a[6].pieces == ("At", "ö") and a[7].pieces == ("At", "ö")
    assert a[-1].pieces == tuple(p)
    assert a[-1].text == "At\n\nö\n\n€"


def test_repeated_addresses_and_empty_input():
    assert ordered(["ab", "cd"], [1, 0, 0, 1]) == ["cd", "ab"]
    for row in ([-1], [2]):
        with pytest.raises(ValueError):
            ordered(["ab", "cd"], row)
    assert list(contexts([], enc, dec, (10,)))[0].tokens == 0
    for widths in ((), (0,), (1, 1), (3, 2)):
        with pytest.raises(ValueError):
            list(contexts([], enc, dec, widths))
    with pytest.raises(ValueError):
        make_prefix("aba", [3], b"xyz", dec)


def test_normalized_bridges():
    x, y = list(contexts(["A cat", "runs.\n\nHome!"], enc, dec, (3, 100)))

    def values(q):
        return measure(reference(q), y, x)

    assert values("cat runs")["flat_only"] == 1
    assert values("cat runs")["strict"] == 0
    assert values("runs home")["piece"] == 1
    assert values("runs. Home")["normalized_only"] == 0
    assert values("runs.\n\nHome")["strict"] == 1
    assert values("the")["hit"] == 1 and values("the")["piece"] == 0
    assert values("## A cat")["piece"] == 1
    assert values("cat")["strict"] == 1
    for bad in (None, "", " "):
        assert values(bad)["hit"] == 0
    assert normalize("A.A. The Mr. MØ!") == "aa mr mø"


def test_qualification_lost_by_normalizer():
    prefixes = list(contexts(["from the rest"], enc, dec, (7, 8, 13)))
    assert [measure(reference("from th"), p)["hit"] for p in prefixes] == [1, 0, 0]
    assert [measure(reference("from th"), p)["strict"] for p in prefixes] == [1, 1, 1]


@pytest.mark.parametrize("seed", range(32))
def test_against_separate_implementations(seed):
    rng = np.random.default_rng(seed)
    alphabet = list("a An the aa Ü鄭ß。Σοςς\n\t" + punctuation)
    text = ["".join(rng.choice(alphabet, int(rng.integers(1, 75)))) for _ in range(19)]
    p = ordered(text, rng.integers(0, 19, 40))
    grid = np.arange(1, 700, 17).tolist()
    for k, item in zip(grid, contexts(p, enc, dec, grid), strict=True):
        assert item == direct(p, enc, dec, k)
        s = item.text
        check = "".join(c for c in s.lower() if c not in set(punctuation))
        expected = " ".join(re.sub(r"\b(a|an|the)\b", " ", check).split())
        assert normalize(s) == expected
