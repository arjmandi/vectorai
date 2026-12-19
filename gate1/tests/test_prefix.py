import numpy as np
import pytest
import word_prefix as prefix
from lexical_static import choose


def test_prefix():
    words = prefix.words()
    for i, w in enumerate(words):
        assert len(w) == prefix.LENGTHS[i]
        assert sum(t.startswith(w) for t in words) == 1
    rng = np.random.default_rng(59)
    code = rng.integers(len(words), size=2000)
    table = rng.normal(size=(len(words), 24))
    n = prefix.HEADER.size + (int(prefix.LENGTHS[code].sum()) + 7) // 8
    wire = prefix.encode(code, n)
    np.testing.assert_array_equal(prefix.solve(wire, table), table[code])
    with pytest.raises(ValueError):
        prefix.encode(code, n - 1)
    with pytest.raises(ValueError):
        prefix.solve(wire + b"\xaa", table)
    with pytest.raises(ValueError):
        prefix.solve(wire[:33] + bytes([wire[33] ^ 128]) + wire[34:], table)


def test_lagrangian():
    rng = np.random.default_rng(60)
    x = rng.normal(size=(400, 24))
    table = rng.normal(size=(len(prefix.LENGTHS), 24))
    code, penalty = choose(x, table, 1060)
    assert prefix.LENGTHS[code].sum() <= 1060
    values = np.sum((x[:, None] - table) ** 2, axis=2) + penalty * prefix.LENGTHS
    np.testing.assert_allclose(values.min(axis=1), values[np.arange(len(x)), code])
    assert np.all(choose(x, table, len(x))[0] == 0)
    with pytest.raises(ValueError):
        choose(x, table, len(x) - 1)
