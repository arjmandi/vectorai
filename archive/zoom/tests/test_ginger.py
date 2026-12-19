import pytest

from src.ginger import Source


def test_utf8_inside_word():
    s = Source.make(
        dict(
            title="T",
            question="Q?",
            plaintext="  Café «Évora».\n\tArc  ",
            ranges=[(3, 7), (10, 15), (21, 24)],
            id=8,
        ),
        True,
    )
    assert s.ids["tokens"] == ["Café", "«Évora».", "Arc"]
    assert s.passages.tolist() == [[0, 1, 1], [1, 2, 1], [2, 3, 1]]
    assert s.visible(3, 7) == (0, 1)
    assert s.visible(7, 8) is None
    a, b = s.bytes(1, 2, True)
    assert s.raw[a:b].decode() == "Évora"
    assert s.raw[slice(*s.bytes(0, 3))].decode() == "Café «Évora».\n\tArc"


def test_repeated_candidate_not_silent():
    with pytest.raises(ValueError):
        Source.make(
            dict(title="T", question="Q?", plaintext="abc def", ranges=[(0, 3), (1, 3)], id=1)
        )
