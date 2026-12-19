from io import BytesIO

import orjson
import pytest

from src.caraway import decode, encode, normalized, original, pack, title_group


def test_full_answer_separation_and_exact_token_addresses():
    doc = {
        "title": "City!",
        "tokens": {
            "token": ["<P>", "One", "red red", "word", "</P>"],
            "is_html": [True, False, False, False, True],
        },
    }
    a = dict(
        id="01",
        document=doc,
        question={"text": "What color?"},
        long_answer_candidates=dict(start_token=[0], end_token=[5], top_level=[True]),
        annotations={"why": "never given to the reader"},
    )
    x, g = pack(a)
    assert "annotations" not in x and g["annotations"] == a["annotations"]
    assert original(x) == (["One", "red", "red", "word"], [1, 2, 2, 3])
    assert x["candidates"] == [(0, 5, 1)]
    a["annotations"] = {"wrong": 42}
    assert pack(a)[0] == x
    assert normalized("  NEW York?") == normalized("New-York")
    assert title_group("  NEW York?") == title_group("New-York")


def test_binary_frames_reject_early_end():
    f = BytesIO()
    for i in range(5):
        encode(f, {"i": i})
    assert [orjson.loads(b)["i"] for b in decode(BytesIO(f.getvalue()))] == list(range(5))
    with pytest.raises(ValueError):
        list(decode(BytesIO(f.getvalue()[:-1])))
