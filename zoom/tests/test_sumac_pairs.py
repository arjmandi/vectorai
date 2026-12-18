import numpy as np

from src.sumac_pairs import decisions, decode, inventory, select


def test_source_ties_ignore_order():
    scores = np.array([[0, 1, 0.4], [0, 2, 0.4], [1, 3, 0.2], [0, 2, 0.3]])
    docs = np.array([9, 0, 1, 7])
    order = np.array([1, 0, 3, 2])
    np.testing.assert_array_equal(docs[select(scores, docs)], [0, 7])
    np.testing.assert_array_equal(docs[order][select(scores[order], docs[order])], [0, 7])


def test_decode_matches_full_search_and_normalization():
    rng = np.random.default_rng(815)
    lengths = np.array([1, 5, 14, 30, 31, 42, 66, 79])
    x = rng.normal(size=(len(lengths), 101, 2)).astype("f")
    loc, peak = decode(x, lengths)
    for i, n in enumerate(lengths):
        v = x[i, :n]
        a, b = max(
            ((j, k) for j in range(n) for k in range(j, min(j + 30, n))),
            key=lambda t: v[t[0], 0] + v[t[1], 1],
        )
        np.testing.assert_array_equal(loc[i], [a, b + 1])
        expected = v[a, 0] + v[b, 1] - np.log(np.exp(v.astype(float)).sum(0)).sum()
        np.testing.assert_allclose(peak[i], expected, atol=1.0e-6)
    x[:] = 0
    np.testing.assert_array_equal(decode(x, lengths)[0], np.tile([0, 1], (len(x), 1)))


def test_secondary_predictions_have_no_source_side_input():
    rng = np.random.default_rng(12)
    z = rng.uniform(size=(6, 33, 9))
    r, s = rng.normal(size=(2, 6))
    length = np.array([9, 4, 29, 25, 32, 12])
    outputs = decisions(z, r, s, length, "solve")
    assert set(outputs) == set(inventory("check")[:9])
    np.testing.assert_allclose(outputs["solve_teacher_source"][:, 2], r)
    np.testing.assert_allclose(outputs["solve_mean_cosine"][:, 2], s)
    for t in outputs.values():
        assert t.shape == (6, 3)
        assert np.all(t[:, 1] <= length)
