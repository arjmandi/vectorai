import numpy as np
import pytest

from src.glimpse import BASE, OMEGA, PRIOR, load, prepare
from src.landmarks import Dictionary
from src.surprise import Batch, Chosen


def dummy(d):
    return np.full((len(d.keys), 2), [0.25, 0.04])


def test_moments(tmp_path):
    texts = ["monday lake sunday lake", "apple Monday lake", "apple yes apple no"]
    idx = prepare(texts, dummy)
    path = tmp_path / "test.npz"
    idx.save(path)
    book = load(path)
    for k in ("ptr", "chapter", "length", "prior", "data"):
        np.testing.assert_array_equal(getattr(book, k), getattr(idx, k))
    d = Dictionary.build(texts)
    q = d.queries(["apple apple yes", "lake sunday", "monDAY", "unknown"])
    ref = Batch(Chosen(d, dummy(d)), q.copy()).solve(PRIOR)[-1]
    result = np.zeros_like(ref)
    for i, _key in enumerate(book.index):
        a, b = book.ptr[i : i + 2]
        count = q.toarray()[:, i]
        result[:, book.chapter[a:b]] += (
            np.where(count > 0, 1 + np.log(np.maximum(1, count)), 0.0)[:, None] * book.prior[a:b]
        )
    np.testing.assert_allclose(ref, result, atol=1e-12)
    start = book.ptr[book.index[next(w for w in book.index if w.startswith("lak"))]]
    assert book.chapter[start] == 0
    z = book.data[start, len(BASE) + 2 :].reshape(-1, 2)
    theta = OMEGA[:, None] * np.array([0.375, 0.875])
    np.testing.assert_allclose(z[:, 0], np.cos(theta).mean(1), atol=1e-7)
    np.testing.assert_allclose(z[:, 1], np.sin(theta).mean(1), atol=1e-7)


def test_integrity():
    book = prepare(["forest brook fish", "warm brook noted"], dummy)
    book.chapter[-1] = book.n
    with pytest.raises(ValueError):
        book.verify()
