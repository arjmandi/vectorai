import json

import pytest

from src.book import Edition
from src.data import OUT
from src.focus import expand


@pytest.mark.parametrize(
    "text,quote",
    [
        ("She made a plan. However, the trip was postponed. A day passed.", "plan"),
        ("\tTwo books. They arrived yesterday. Not too early.", "yesterday"),
        ("He hit the brakes.\n\nNo speed was reported.", "brakes.\n\nNo"),
        ("Léa saw a tree. 🌱 A new seedling grew.\n", "🌱"),
        ("One.\n\nTwo.\n\nThree.", "\n\n"),
    ],
)
def test_interval(text, quote):
    a = text.index(quote)
    b = a + len(quote)
    x, y = expand(text, a, b)
    assert 0 <= x <= a < b <= y <= len(text)
    if quote == "plan":
        assert "postponed" in text[x:y]
    if quote == "yesterday":
        assert "books" in text[x:y]


def test_episode_focus():
    d = Edition(OUT / "library.vzb")
    for x in json.loads((OUT / "library-citations.json").read_text()):
        prev = ""
        for k in range(4):
            info = d.focus(x, k)
            view = info["text"]
            a, b = info["highlight"]
            assert view[a:b] == x["quote"] and prev in view
            prev = view
        assert prev == d.text()
        with pytest.raises(ValueError):
            d.focus(dict(x, edition="old"))
