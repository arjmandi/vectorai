from types import SimpleNamespace

import numpy as np
import pytest

from src.xp_budget import QUANTUM
from src.xp_data import Request
from src.xp_place import Measurements, Page, geometry, letters, measure, native, place


def test_native_strict_fraction_and_tile():
    x = np.zeros((31, 2), "f")
    x[:, 1] = -12
    x[[1, 12, 13, 14, 24, 27], 1] = 12
    a = SimpleNamespace(
        ids=np.zeros(len(x)),
        n=2,
        doc=np.array([0, 0, 1]),
        starts=np.array([0, 1, 2, 4]),
        spans=np.array([[0, 44, 1, 11], [47, 50, 12, 22], [2, 5, 24, 26], [5, 11, 26, 30]]),
    )
    m = measure(a, np.ones(2), x)
    assert m.ptr.tolist() == [0, 2, 4]
    assert m.features[:, 1].tolist() == [0.1, 0.3, 0.5, 0.25]
    assert m.features[:, 3:].tolist() == [[0, 0], [1, 0], [1, 1], [1, 0]]
    assert np.allclose(m.features[:, 0], m.features[:, 1], atol=1.0e-5)
    assert m.get(1)[0].tolist() == [[2, 5], [5, 11]]


def test_whitespace_and_character_accounting():
    s = "Tag  no, or yes!"
    b = np.array([[0, 3], [5, 7], [9, 11], [12, len(s)]])
    assert native(s, b, [1, 1, 1, 1]) == [(0, 7), (9, len(s))]
    assert native(s, b, [1, 0, 0, 0]) == [(0, 3)]
    p = Page.from_text([s])
    f = np.tile([0.75, 1, 1, 1, 1], (4, 1))
    w = letters(s, p.text.begin, p.text.end, b, f)
    assert w[:, 4].tolist() == [3, 2, 2, 4]
    assert w[:, 0].tolist() == [2.25, 1.5, 1.5, 3.0]
    with pytest.raises(ValueError):
        letters(s, p.text.begin, p.text.end, b[::-1], f)


def test_one_missing_neighbor_paid_in_full_and_marked():
    chunks = ["We did not", "go home.", "Okay.", "Hello.", "Word.", "Away."]
    p = Page.from_text(chunks)
    docs = (4, 0, 3, 2, 5)
    texts = tuple(chunks[i] for i in docs)
    book = Request("What?", texts, docs, 4)
    m = Measurements(
        np.zeros(5), np.array([[0, len(s)] for s in texts]), np.ones((5, 5)), np.arange(6)
    )
    cuts, extra, answer, touched, audit, visible = place(p, book, m, 0, True)
    assert cuts.tolist() == [[7, 8], [0, 5], [6, 7], [5, 6], [8, 9]]
    assert extra.tolist() == [0, 2, 0, 0, 0]
    assert answer.shape == (64, 3, 5) and answer.all()
    assert touched.all()
    assert audit.tolist() == [[7, 0, 5, 1, 1, 9, 2, 0]] * 2
    assert visible.shape == (10, 4)
    score = geometry(p, docs, m, 0)[-1]
    assert score[0, 1] == round(QUANTUM * 8 / 15)
    assert score[1, 1] == round(QUANTUM * 8 / 30)


def test_two_passages_for_one_unit_do_not_double_charge():
    chunks = ["Not a", "game.", "Yes.", "Stop.", "Maybe."]
    p = Page.from_text(chunks)
    docs = (1, 0, 2, 4, 3)
    texts = tuple(chunks[i] for i in docs)
    m = Measurements(
        np.zeros(5), np.array([[0, len(s)] for s in texts]), np.ones((5, 5)), np.arange(6)
    )
    cuts, extra, touched, audit, _, x = geometry(p, docs, m, 0)
    assert cuts.tolist() == [[0, 3], [3, 4], [5, 6], [4, 5]]
    assert not extra.any() and touched.all()
    assert audit.tolist() == [[6, 0, 4, 0, 0, 6, 0, 0]] * 2
    assert x[0, 0] == QUANTUM and x[1, 0] == round(QUANTUM * 7 / 9)


def test_cut_word_in_scope_and_empty_mask():
    text = "Nobody went. Somebody left."
    page = Page.from_text([text])
    a = Request("Who?", (text,), (0,), -1)
    m = Measurements(
        np.zeros(1),
        np.array([[0, 4], [4, len(text)]]),
        np.array([[0.5, 0.8, 0.2, 1, 0], [0.2, 0, 0, 0, 0]]),
        np.array([0, 2]),
    )
    cuts, extra, answer, touched, audit, visible = place(page, a, m, 0, True)
    assert cuts.tolist() == [[0, 2], [2, 4]] and not extra.any()
    assert audit[0, :4].tolist() == [1, 1, 1, 1]
    assert audit[1].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
    assert answer[0].all() and not answer[8].any()
    assert visible.tolist() == [[0, 0, 0, 4]] and touched.sum() == 1


def test_all_panels_roundtrip_with_padding():
    from experiments.xp_place import pack, sample, unpack

    txt = "It is right. It is not left."
    req = Request("What?", (txt,), (0,), -1)
    page = Page.from_text([txt])
    data = Measurements(
        np.zeros(1),
        np.array([[0, 12], [13, len(txt)]]),
        np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]]),
        np.array([0, 2]),
    )
    part = place(page, req, data, 0)
    z = pack([part] * 5, False)
    whole = unpack(z, False, 5)
    assert whole["mask"].shape == (24, 3, 10)
    for i in range(5):
        for x, y in zip(part, sample(whole, i), strict=True):
            assert np.array_equal(x, y)
    z["mask"][0, 0, -1] ^= 128
    with pytest.raises(ValueError):
        unpack(z, False, 5)
