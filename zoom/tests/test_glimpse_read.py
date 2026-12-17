import numpy as np
import pytest

from src.glimpse import prepare
from src.glimpse_read import (
    CAPS,
    COLUMNS,
    DIRECT,
    LOCATION,
    WIDTH,
    Batch,
    centered,
    history_compare,
    keys,
    reader,
    stats,
)


def index():
    return prepare(
        ["ab ba cd dz uv ac cd ef", "zh az in az cd az ef xy ab bc", "as cd ab zh cd ef gh uv"],
        lambda d: np.full((len(d.keys), 2), [0.25, 0.04]),
    )


def test_order():
    book = index()
    prompts = ["ab cd ef uv", "uv ef cd ab", "ab cd ab ef uv cd", "nonexistent"]
    data, x, bill = stats(book, prompts)
    assert np.array_equal(data.sizes[:, 0], [4, 4, 6, 1]) and x.shape == (4, 5, 3, WIDTH)
    np.testing.assert_allclose(x[1, :, :, :LOCATION], x[0, :, :, :LOCATION], atol=1e-12)
    np.testing.assert_allclose(x[1, :, :, LOCATION:], -x[0, :, :, LOCATION:], atol=1e-12)
    np.testing.assert_allclose(x[2, :, :, LOCATION:], x[0, :, :, LOCATION:], atol=1e-12)
    assert np.abs(x[0, :, :, LOCATION:]).max() > 0.01
    assert (bill[3] == 0).all() and (x[3, :, :, : COLUMNS - 1] == 0).all()
    assert bill[2, 0, 1] == bill[0, 0, 1] and bill[2, 0, 2] > bill[0, 0, 2]
    ref, b = reader(book, brute=True).batch(*data.inputs())
    np.testing.assert_allclose(x, ref, atol=1e-13)
    np.testing.assert_array_equal(b, bill)


def test_service():
    book = index()
    rng = np.random.default_rng(2027)
    prompts = [
        " ".join(rng.choice(list(book.index), size=i)) for i in (15, 24, 49, 60, 205, 136, 9)
    ]
    data, x, bill = stats(book, prompts)
    stream = reader(book)
    for i, request in enumerate(prompts):
        words = request.split()
        stream.begin()
        a = 0
        for j, k in enumerate(CAPS):
            b = min(k or len(words), len(words))
            observed = stream.step(keys(book.index, " ".join(words[a:b])))
            np.testing.assert_array_equal(observed, x[i, j])
            np.testing.assert_array_equal(stream.charges(), bill[i, j])
            a = b
    np.testing.assert_allclose(history_compare(book, prompts), x[:, -1, :, 0], atol=1e-12)
    for i, name in enumerate(DIRECT):
        raw, _ = reader(book, name).batch(*data.inputs())
        np.testing.assert_array_equal(raw[..., 0], x[..., i])
    for name in ("positions", "counts", "independent"):
        prior, _ = reader(book, name).batch(*data.inputs())
        np.testing.assert_array_equal(prior, x[..., : prior.shape[-1]])
    raw, _ = reader(book).batch(*data.full())
    np.testing.assert_array_equal(raw[:, 0], x[:, -1])
    assert np.isfinite(centered(raw[:, 0])[1]).all()


def test_invalid():
    book = index()
    with pytest.raises(ValueError):
        reader(book).step(np.array([len(book.index)], np.int32))
    with pytest.raises(ValueError):
        reader(book).batch(np.array([1], np.int32), np.array([[2]], np.int32))
    with pytest.raises(ValueError):
        reader(book, "simple", True)
    with pytest.raises(ValueError):
        Batch.from_text(book.index, [" "])
