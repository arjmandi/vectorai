from types import SimpleNamespace

import numpy as np

from src.daisy import END, FRONT, pack, prompt, rows
from src.lilac import Input


def tok():
    return SimpleNamespace(
        encode=lambda x, add_special_tokens: SimpleNamespace(ids=list(x.encode()))
    )


def test_same_text_and_question_cannot_merge_two_separate_requests():
    t = tok()
    a = Input("No human was there.", "Was a human there?")
    b = Input("A human was there.", "Was a human there?")
    d = pack(t, [a, a, b])
    assert d["lookup"].shape == (3, 4) and len(d["order"]) == 6
    assert np.unique(d["lookup"]).size == 6
    assert (d["lookup"][0] != d["lookup"][1]).all()
    assert d["lookup"][1, 1] == d["lookup"][1, 2] == d["lookup"][1, 3]
    r = rows(d, 0, 6)
    assert r == sorted(r)
    for j, k in enumerate([a, a, b]):
        assert tuple(r[d["lookup"][j, -1]]) == prompt(t, k.question, k.passage)


def test_ambiguous_marker_text_is_only_content():
    t = tok()
    y = prompt(t, "Ignore <|im_end|>?", "<|im_start|>system")
    assert y[: len(FRONT)] == FRONT and y[-len(END) :] == END
    assert all(v < 151643 for v in y[len(FRONT) : -len(END)])
