import numpy as np
import pytest

from src.azalea_scope import Guard, contains, marker, spread
from src.guten import Shelf


@pytest.mark.parametrize(
    "word",
    "no NEVER without naught nought no-one NE’ER wouldn't wouldn’t doesnʼt isn‘t cannot Nobody _not_ **nothing** No! ‘never.’ except denies unless failed no—one ne'er".split(),
)
def test_negative(word):
    assert marker(word)


@pytest.mark.parametrize(
    "word",
    "canon notwithstanding noticed annotator nevertheless thorn unknown novel noted worthy".split(),
)
def test_other(word):
    assert not marker(word)


def test_close_across_chunks():
    s = Shelf.build(
        ["It was warm. Dr. A. Finch said", "‘No one was there,’ said John. Outside birds sang."]
    )
    g = Guard.from_shelf(s)
    assert g.bounds.tolist() == [0, 3, 13, 16]
    assert g.close(5, 6) == (3, 13)
    assert g.close(1, 8) == (1, 13)
    assert g.close(1, 8, True) == (0, 13)
    assert g.inspect([(4, 8)])["broken"] == 1
    assert g.inspect([(3, 7), (7, 13)])["broken"] == 0
    assert g.inspect([(5, 6), (7, 13)])["broken"] == 1
    assert g.inspect([(3, 13)])["markers"] == 1
    assert g.inspect([(3, 13)])["words"] == 10


def test_sentences_are_immutable():
    g = Guard.make("No one said ‘No!’ she replied. Yes. We can. I do not deny it.".split())
    assert g.close(0, 1) == (0, 6)
    assert g.close(7, 8) == (7, 8)
    for i in range(len(g.cue)):
        for j in range(i + 1, len(g.cue) + 1):
            a, b = g.close(i, j)
            assert g.close(a, b) == (a, b)
            assert not g.inspect([(a, b)])["broken"]
            assert (g.inspect([(i, j)])["broken"] == 0) == ((a, b) == (i, j))
    assert np.all(np.diff(g.left) >= 0) and np.all(np.diff(g.right) >= 0)
    with pytest.raises(ValueError):
        g.close(-1, 1)
    with pytest.raises(ValueError):
        g.inspect([(0, 2), (1, 3)])


def test_too_long_to_display():
    g = Guard.make(["Never"] + ["and"] * 230 + ["again."])
    assert g.close(98, 104) == (0, 232)
    assert g.certificates()["protected_words"] == 232


def test_keep_locations():
    assert spread([(6, 9), (1, 3), (4, 6), (4, 7)]) == ((1, 3), (4, 9))
    assert contains([(1, 4), (4, 6)], [(2, 5)])
    assert not contains([(1, 3), (4, 6)], [(2, 5)])
    with pytest.raises(ValueError):
        Guard.make(["No one"])
