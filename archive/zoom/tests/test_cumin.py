from types import SimpleNamespace

import pytest

from src.cumin import address, clean, fold, integrate
from src.native import extension


def test_fingerprints_and_borders():
    buf = [b"a" * 80, b"xy" * 40, ("מחר" * 50).encode()[:80], b"a" * 80]
    match = extension("cumin").Prefixes(buf)
    match.compare(b"a" * 79)
    assert match.keep() == [True] * 4
    match.compare(b"X" + buf[0])
    assert match.keep() == [False, True, True, False]
    match.compare(buf[2] + b"z")
    match.compare(buf[1])
    assert not any(match.keep())
    with pytest.raises(ValueError):
        extension("cumin").Prefixes([b""])


def test_one_exact_address():
    raw = "<P> one blue bird blue . </P>"
    item = dict(
        question="color?", detected_answers=[dict(text="blue", char_spans=[[8, 11], [18, 21]])]
    )
    assert address(raw, item, clean(raw)) == (1, 2)
    item["detected_answers"][0]["text"] = "Blue"
    assert address(raw, item, clean(raw)) is None
    assert 0 <= fold("hello") < 32


def test_train_only_centering():
    net = SimpleNamespace(
        t=SimpleNamespace(encode=lambda x, add_special_tokens: SimpleNamespace(ids=[1] * 75)),
        pieces=lambda x: (88, 89) if x == "TARGET" else (5,),
    )
    for pos in (0, 10, 120, 281, 500):
        t = "<P> " + "X " * pos + "TARGET" + " X" * (500 - pos) + " </P>"
        a = t.index("TARGET")
        item = dict(question="X?", detected_answers=[dict(text="TARGET", char_spans=[[a, a + 5]])])
        mode, (ids, info) = integrate(t, item, net)
        prefix, b, c, left, q = info
        assert mode == "used" and prefix == 62 and left and q
        assert len(ids) == 256 and ids[b : c + 1] == [88, 89]
