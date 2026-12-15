from itertools import combinations

import numpy as np
import pytest

from src.article_record import Record
from src.overview import overlap, tokens
from src.reading_card import Card, pack


def example():
    s = ["The bridge opened on Friday.", "The gate is not open.", "Only the river road is open."]
    body = " ".join(s)
    r = Record(
        dict(sentences=s, offsets=[body.index(w) for w in s]),
        body,
        [s[1], "Nobody can pass by that gate.", body],
    )
    return s, r


def test_history_and_addresses():
    s, r = example()
    p = r.sentence([[1], [0, 1], [0, 1, 2]])
    v = r.metrics(p)
    assert v["short"] == v["long"] == 1.0 and v["medium"] == 2.0 / 16.0
    assert v["unique"] == 16 and v["lost_words"] == 0 and v["broken"] == 0
    assert r.opening_order(p)[2] < 1.0
    lost = r.sentence([[1], [0], [0, 1, 2]])
    assert r.metrics(lost)["lost_words"] == 5
    with pytest.raises(ValueError):
        r.opening_order(lost)
    raw = pack(r.body, [[(a, b) for _, a, b in view] for view in p])
    check = Card.open(r.body, raw)
    assert check.view(0) == (s[1],)
    assert check.view(2) == tuple(s)
    for k in range(3):
        assert r.view(k, p[k]).text == " ".join(check.view(k))


def test_auditor_counts():
    s, r = example()
    a = r.body.index(s[1])
    hidden = r.view(0, ((1, a, a + len("The gate is")),))
    assert hidden.stats["broken"] == 1 and hidden.stats["omitted"] == 1
    assert r.guard([0, 2])["excluded_negative"] == 1
    for v in (
        ((1, a - 1, a + 3),),
        ((1, a, a + 2),),
        ((1, a, len(r.body)),),
        ((1, a, a + 3), (1, a, a + 3)),
    ):
        with pytest.raises(ValueError):
            r.view(0, v)


@pytest.mark.parametrize("seed", range(28))
def test_lcs_cap(seed):
    rng = np.random.default_rng(seed)
    body = " ".join(rng.choice(["a", "b", "a-c", "p4", "!"], 8))
    r = Record(dict(sentences=[body], offsets=[0]), body, ["a c p4"] * 3)
    v, h = r.ceiling([0], 0)
    assert 0 <= h <= 1 and 0 <= v <= 1
    seq = body.split()
    for k in range(9):
        for pick in combinations(seq, k):
            assert overlap(tokens(" ".join(pick)), r.target[0])[2] <= v + 1.0e-10
