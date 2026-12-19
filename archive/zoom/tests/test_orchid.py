import numpy as np
import pytest

from src.orchid import addresses, codes, prompt


class Tiny:
    def encode(self, s, add_special_tokens=False):
        assert not add_special_tokens
        if len(s) == 2 and s.isalpha() and s.isupper():
            return type("Encoding", (), dict(ids=[ord(s[0]) * 1000 + ord(s[1])]))()
        return type(
            "Encoding", (), dict(ids=list(map(ord, s)), offsets=[(i, i + 1) for i in range(len(s))])
        )()


def test_spaces():
    assert addresses(" one TWO.", [(0, 1), (1, 3), (3, 4), (4, 8), (8, 9)]).tolist() == [
        -1,
        0,
        0,
        1,
        1,
    ]
    with pytest.raises(ValueError):
        addresses("a b c", [(0, 1), (2, 5)])
    with pytest.raises(ValueError):
        addresses("a b c", [(0, 1), (2, 3)])


def test_assignment():
    a = codes(Tiny(), 48, "a")
    assert a == codes(Tiny(), 48, "a") and len(set(a)) == 48
    assert a != codes(Tiny(), 48, "c")
    assert a[:8] == codes(Tiny(), 8, "a")
    with pytest.raises(ValueError):
        codes(Tiny(), 300, "x")


def test_address_ledger():
    t = Tiny()
    mask = np.array([[1, 0, 0, 0, 0, 0, 1, 0], [1, 1, 0, 0, 0, 0, 1, 1]], bool)
    seq = ["one twø", "no way", "here now"]
    r = prompt(t, "id", "title", seq, mask)
    assert r["selected"].tolist() == [0, 2]
    assert r["count"].tolist() == [[3, 4], [6, 7]]
    assert r["length"].tolist() == [6, 7]
    assert np.unpackbits(r["paid"], axis=1).sum(1).tolist() == [7, 13]
    blank = prompt(t, "id", "title", seq, np.vstack([mask, mask[0] * False]))
    assert blank["count"][-1].sum() == 0 and blank["paid"][-1].sum() == 0
    mask[0, 5] = True
    with pytest.raises(ValueError):
        prompt(t, "id", "title", seq, mask)
