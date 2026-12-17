import numpy as np
import pytest

from src.azalea_words import (
    CUT,
    INPUTS,
    KINDS,
    STEPS,
    coordinates,
    cross,
    diagnostics,
    fits,
    matrix,
    probe,
    ridge,
    targets,
)
from src.guten_subject import Subject


def test_separated_measurements():
    rng = np.random.default_rng(42)
    raw = rng.random((8, 424), dtype=np.float32)
    a = matrix(raw)
    raw[:, 4:360:6] = 0.0
    b = matrix(raw)
    np.testing.assert_array_equal(a[:, :CUT], b[:, :CUT])
    assert np.abs(a[:, CUT:] - b[:, CUT:]).sum() > 0
    raw[0, 0] = -1
    with pytest.raises(ValueError):
        matrix(raw)


def test_closed_form_with_constants():
    rng = np.random.default_rng(28)
    x = rng.normal(size=(45, INPUTS))
    x[:, 1] = 5.0
    y = rng.normal(size=(45, 4))
    w = ridge(cross(x, y), "direct")
    select = np.r_[0, 2:CUT]
    z = x[:, select]
    std = z.std(0)
    z = (z - z.mean(0)) / std
    beta = np.linalg.solve(z.T @ z + 0.25 * len(x) * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
    np.testing.assert_allclose(x @ w[1:] + w[0], z @ beta + y.mean(0), atol=1e-8)
    assert np.all(w[1 + CUT :] == 0)


def test_blinded_book_groups():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(24, INPUTS))
    y = rng.normal(size=(24, 4))
    books = [cross(x, y), cross(x, y * 2), cross(x, y * 3)]
    before = fits(books, folds=2)
    books[0] = cross(x, y * 10)
    after = fits(books, folds=2)
    np.testing.assert_array_equal(before[1], after[1])
    assert np.abs(after[2] - before[2]).sum() > 0
    assert np.all(before[:, 1, 1 : CUT + 1] == 0)
    assert probe(x, before[0]).shape == (24, len(KINDS), 4)


def test_many_placements():
    ptr = np.arange(STEPS + 1) * 3
    d = dict(ptr=ptr, lo=ptr[:-1], hi=ptr[1:])
    _, x = coordinates(d)
    assert x.tolist() == list(range(24))
    y = targets(d, Subject(224, ([(1, 4, 0), (21, 24, 0)],)))
    assert y[:, 0].sum() == 6
    assert np.isclose(y[:, 3].reshape(-1, 3).sum(1), 0, atol=1e-7).all()
    result = diagnostics(d, y, np.stack([y] * 3, axis=1))
    for r in result:
        assert r["present"] == r["pick"] == 1 and r["within"] == r["eligible"] == 3
