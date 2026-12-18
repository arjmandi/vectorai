from types import SimpleNamespace

import numpy as np
import pytest

from src.tamarind import VOCAB, Lexical, fingerprint


def lex(ids=(4, 4, 2, 4), ptr=(0, 3, 4)):
    return Lexical(np.array(ids), np.array(ptr), np.array([[0, 1], [1, 2], [2, 3], [0, 1]]))


def test_type_counts_are_per_document_and_never_see_query_tokens():
    d = lex()
    q = lex((7, 7, 4, 7))
    idf = d.idf()
    assert idf.shape == (VOCAB,)
    assert idf[4] == 0.25
    assert np.isclose(idf[7], 0.25 + np.log(3))
    assert np.isclose(idf[2], 0.25 + np.log(1.5))
    ids, ty, pos, w = q.pack([0, 1], "query", idf)
    assert np.array_equal(ids[0], [101, 7, 7, 4, 102, 0, 0, 0])
    assert not ty.any() and np.array_equal(pos, np.arange(8))
    assert np.allclose(w[0, 0, 1:4], 1 / 3)
    assert np.isclose(w[0, 1, 3], 0.25 / (0.25 + 2 * idf[7]))
    assert np.all(w[1, :, 1] == 1) and not w[:, :, 0].any()


def test_dummy_and_trailing_separator_never_enter_a_source_mean():
    d = lex()
    ids, ty, pos, w = d.pack([1, 0], "doc", d.idf())
    assert np.array_equal(ids[1], [101, 102, 4, 4, 2, 102, 0, 0])
    assert np.array_equal(ids[0], [101, 102, 4, 102, 0, 0, 0, 0])
    assert not ty[:, :2].any() and ty[:, 2:].all()
    assert np.array_equal(pos, [0, 15, 16, 17, 18, 19, 20, 21])
    assert np.all(w[:, :, :2] == 0)
    assert np.all(w[0, :, 3:] == 0) and np.all(w[1, :, 5:] == 0)
    both = w @ np.repeat(ids[:, :, None].astype(float), 3, axis=2)
    assert np.allclose(both[0], 4)
    assert np.allclose(both[1, 0], 10 / 3)
    assert np.all(both[1, 1] < both[1, 0])


def test_check_original_token_geometry():
    d = lex()
    fake = SimpleNamespace(
        encode_batch=lambda s, add_special_tokens: [
            SimpleNamespace(ids=[4, 4, 2], offsets=[(0, 1), (1, 2), (2, 3)]),
            SimpleNamespace(ids=[4], offsets=[(0, 1)]),
        ]
    )
    report = d.verify(["xxy", "x"], fake, "doc")
    assert report["lexical"] == 4 and report["active"] == 10 and not report["clipped"]
    with pytest.raises(ValueError):
        d.verify(["xx", "x"], fake, "query")
    with pytest.raises(ValueError):
        lex((4, 4, 1, 4)).verify(["xxy", "x"], fake, "query")
    with pytest.raises(ValueError):
        lex((4, 4, 2, 0))
    with pytest.raises(ValueError):
        lex(ptr=(0, 0, 4))
    with pytest.raises(ValueError):
        d.pack([2], "doc", d.idf())
    assert fingerprint(d.ptr) != fingerprint(d.ptr[:, None])
    assert fingerprint(d.ptr) != fingerprint(d.ptr.astype("f"))
