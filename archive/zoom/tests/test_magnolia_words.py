from dataclasses import dataclass

import numpy as np

from src.magnolia_words import (
    COLUMNS,
    METHODS,
    SIZE,
    augment,
    estimate,
    fit,
    gram,
    observation,
    proxy,
)


def test_missing_measurements():
    record = dict(
        keep=np.array([[0, 2], [0, 1]]),
        offset=np.arange(0, 13, 3),
        full=-np.arange(12, dtype="f"),
        base=-np.ones(12, "f"),
    )
    q = observation(record)
    assert q[:, 0].tolist() == [-1.0, -4.0, -7.0, -10.0]

    @dataclass
    class Base:
        names: tuple
        x: np.ndarray

    raw = Base((), np.zeros((2, 3, 0)))
    z = augment(q, np.array([[0, -1, 1], [2, 3, -1]]), raw)
    assert len(set(z.names)) == len(z.names) == z.x.shape[2]
    assert np.array_equal(z.x[:, :, 0], [[-1, 0, -4], [-7, -10, 0]])
    assert np.array_equal(z.x[:, :, 1], [[0, 0, -3], [0, -3, 0]])


def test_nested_features():
    rng = np.random.default_rng(864)
    x = rng.normal(size=(90, SIZE))
    y = rng.normal(size=(len(x), 4))
    z = fit(gram(x, y))
    v = estimate(x, z)
    for i, k in enumerate(METHODS):
        assert np.all(z[i, 1 + COLUMNS[i] :] == 0)
        x2 = x.copy()
        x2[:, COLUMNS[i] :] = 13
        assert np.array_equal(v[:, i], estimate(x2, z)[:, i])
        p = proxy(v, k)
        for t in range(3):
            assert np.array_equal(p[:, t], v[:, i])
