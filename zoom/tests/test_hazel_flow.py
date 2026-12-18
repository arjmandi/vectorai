import numpy as np

from src.hazel import Tree, prefix
from src.hazel_flow import Extension, Layout, edges, laws, nomination, output_targets, site


def test_conditional_and_raw_mass():
    data = np.array([prefix(x) for x in [[5, 7], [5, 4, 8], [5, 4, 0], [1]]])
    tree = Tree.make(data)
    a = Layout.make(tree)
    assert a.paths == ((5,), (5, 4))
    np.testing.assert_array_equal(a.mask, [[1, 0], [1, 1]])
    x = edges(tree)
    np.testing.assert_array_equal(x[:, 1], [1, 5, 4, 7, 0, 8])
    z = np.log([0.2, 0.6, 0.1, 0.4, 0.5, 0.5])
    word, _, norm = laws(tree, z)
    np.testing.assert_allclose(np.exp(word[:, -1, 1]), [0.6, 0.075, 0.075, 0.25])
    np.testing.assert_allclose(np.exp(word[:, -1, 0]), [0.24, 0.03, 0.03, 0.2])
    np.testing.assert_allclose(np.exp(norm), [0.8, 0.5, 1.0])
    np.testing.assert_array_equal(nomination(tree, z, 2), [0, 3])
    assert len(site(tree, z)) == 2


def test_same_tokens_allocate_uniformly():
    z = np.array([prefix(x) for x in [[2], [2], [2], [4]]])
    tree = Tree.make(z)
    word, _, _ = laws(tree, np.log([0.6, 0.3, 0.2]))
    np.testing.assert_allclose(np.exp(word[:, -1, 1]), [2 / 9] * 3 + [1 / 3])
    assert all(len(k) <= 1 for k in Layout.make(tree).paths)


def test_separated_extended_outputs():
    v = Extension(1, [1, 7, 8], np.array([[1, 0, 7], [2, 2, 10]]), 0, 2)
    w = Extension(2, [1, 5], np.array([[1, 1, 6]]), 0, 1)
    pos, arc = output_targets([v, w])
    np.testing.assert_array_equal(pos, [0, 2, 4])
    np.testing.assert_array_equal(arc[:, 0], [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(arc[1::2, 1], [7, 10, 6])
