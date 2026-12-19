from itertools import product
from random import Random

import numpy as np
import pytest

from src.acacia import brute, documents, inventory
from src.guten import Shelf


def packed(a):
    rows = a.flags()
    assert a.bits.shape[0] == len(rows)
    assert rows.shape[1] == a.n
    unique = {sum(int(x) << i for i, x in enumerate(r)) for r in rows}
    assert len(unique) == len(rows)
    return unique


def test_repeated_disjoint_and_blank():
    docs = [["east"], ["west"], ["east west"]]
    i = inventory(docs)
    assert packed(i) == {0, 4, 5, 6, 7} == brute(docs)
    assert i.found([1, 1, 1]) and not i.found([1, 1, 0])
    assert packed(inventory([[], [""], [" \t", "\n"]])) == {0}
    assert packed(inventory([[], []])) == {0}
    with pytest.raises(ValueError):
        i.found([1, 1, 2])
    with pytest.raises(ValueError):
        inventory([])


def test_all_two_texts_with_break_and_space():
    texts = ["".join(z) for n in range(4) for z in product("a b", repeat=n)]
    for x, y in product(texts, repeat=2):
        data = [(x,), (y,), (x, y), (x + y,)]
        assert packed(inventory(data)) == brute(data)


def test_short_texts_unicode_control_symbols_and_duplicates():
    rng = Random(85513)
    for _ in range(600):
        alphabet = rng.choice(("aab \t", "aab", "x\uffff\x00🙂¿Σ\u2003İ\n ,", "a", "b \u00a0"))
        texts = ["".join(rng.choices(alphabet, k=rng.randrange(16))) for i in range(10)]
        docs = [rng.choices(texts, k=rng.randrange(5)) for _ in range(rng.randrange(1, 16))]
        assert packed(inventory(docs)) == brute(docs)


def test_over_sixty_four_displays():
    docs = [["ab" + str(i), "c" + str(i % 13)] for i in range(222)]
    i = inventory(docs)
    assert packed(i) == brute(docs)
    for s in ("ab12", "ab2", "c9", "9", "x", "abc"):
        assert i.found([any(s in q for q in t) for t in docs])


def test_matching_on_actual_word_coordinates_and_lowercase_lengths():
    from experiments.guten_marks import Mark, positions

    shelf = Shelf.build(["İn \nthis poem.", "In this other story.", "Another poem. \nİn this."])
    views = [(), ((0, 1),), ((0, 2),), ((2, 4),), ((0, 3), (7, 8)), ((3, 7),), ((6, 11),)]
    docs = documents(shelf, views)
    assert docs[2] == ("i̇n \nthis",)
    assert docs[3] == ("poem.", "in")
    o = inventory(docs)
    assert packed(o) == brute(docs)
    for mark in ("poem.", "poem. in", " this", " \nthis", "this ", "i̇n", "̇", "n", "other", ""):
        spans = positions(shelf, Mark(mark, -1))
        hit = [any(u <= a < b <= v for u, v in d for a, b, _ in spans) for d in views]
        assert hit == [bool(mark) and any(mark in s for s in p) for p in docs]
        assert o.found(np.asarray(hit))
