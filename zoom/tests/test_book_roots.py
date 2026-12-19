"""Independent checks for paragraph pooling, duplicates, ties and book boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.book_roots import aggregate, check, links, prepare, stamp, unpack


def test_specials_paid_per_chunk():
    groups = [[1], [1, 2, 3], [2, 3, 4, 5]]
    seq, edges, size = prepare(groups, 2)
    assert seq == [[1], [1, 2], [3], [2, 3], [4, 5]]
    assert list(edges) == [0, 1, 3, 5]
    assert list(size) == [1, 2, 1, 2, 2]
    h = np.array([[1.0, -1.0], [2.0, 4.0], [1.0, 2.0], [3.0, -4.0], [1.0, 1.0]])
    z = aggregate(h, edges, size + 2)
    expected = np.array([[1.0, -1.0], [3.0, 6.0], [4.0, -3.0]])
    assert np.allclose(z, expected / np.linalg.norm(expected, axis=1, keepdims=True))
    with pytest.raises(ValueError):
        prepare([[]], 10)
    with pytest.raises(ValueError):
        aggregate(h, np.array([0, 5, 5]), size + 2)


def test_tiled_links_preserve_adjacent_endpoints_and_ties():
    x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    for m in (1, 2, 3, 5, 100):
        graph = links(x, m)
        assert np.array_equal(graph[:, 3], [1, 0, 3, 2, 0])
        assert np.array_equal(graph[:, 1], [0, 0, 1, 2, 3])
        assert np.array_equal(graph[:, 2], [1, 2, 3, 4, 4])
    with pytest.raises(ValueError):
        links(x[:1], 1)


def test_deserialize_requires_own_anchor():
    mem = SimpleNamespace(Level=SimpleNamespace)
    a = dict(
        words=np.ones(7, "i"),
        code_4=np.zeros((2, 192), "B"),
        edges_4=np.zeros((2, 4), "I"),
        first_4=np.array([0, 4]),
        end_4=np.array([4, 7]),
        chapter_4=np.ones(2, "H"),
        anchors_4=np.array([2, 4]),
    )
    m = unpack(a, mem, 4)
    assert m.code.shape == (2, 192)
    a["anchors_4"][0] = 4
    with pytest.raises(ValueError):
        unpack(a, mem, 4)


def test_hash_sensitivity():
    z = np.arange(4, dtype="i")
    assert stamp({"a": z}) != stamp({"a": z.copy().reshape(2, 2)})
    assert stamp({"a": z}) != stamp({"a": z.astype(float)})
    with pytest.raises(ValueError):
        check(False, "required")
