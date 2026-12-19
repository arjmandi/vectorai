from types import SimpleNamespace

import pytest

from experiments.guten_marks import Mark, attach, matching, positions, verify_window
from src.guten import Shelf


@pytest.mark.parametrize(
    "needle",
    [
        "red",
        "re",
        " blue",
        "blue",
        "RED\nblue",
        "red ",
        "d",
        "ed\nblue ",
        "",
        "   ",
        "red blue",
        "redblue",
        "i\u0307s",
    ],
)
def test_marks(needle):
    b = Shelf.build([" RED\nblue red red   ", "blue", "red", "\nİs or red?"])
    m = Mark(needle.lower(), 0)
    ranges = positions(b, m)
    for left in range(b.n):
        for right in range(left + 1, b.n + 1):
            verify_window(b, left, right, m, ranges)


def test_separated():
    s = Shelf.build(["What happened", "next?"])
    m = Mark("happened next", 0)
    assert matching(s.chunks, m) == positions(s, m) == []
    assert not verify_window(s, 0, s.n, m, [])
    with pytest.raises(ValueError):
        verify_window(s, 0, s.n, m, [(1, 3, 1)])


def test_shuffled():
    m = attach(
        [{"Question": "One?", "Chunk ID": 2, "Chunk Must Contain": "Apple"}],
        SimpleNamespace(questions=["One?"]),
    )
    assert m == [Mark("apple", 2)]
    assert m[0].length == 1
    assert matching(["hello", "APPLE", "Pineapple"], m[0]) == [1, 2]
    with pytest.raises(ValueError):
        attach([], SimpleNamespace(questions=["One?"]))
