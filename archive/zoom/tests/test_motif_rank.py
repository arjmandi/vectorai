import numpy as np
import pytest

from src.motif_rank import SCOPES, labels, representation, simple, term_mass


def synthetic(seed):
    rng = np.random.default_rng(seed)
    n, m, k = 3, 512, 96
    prior = rng.normal(size=(n, m)).astype("f")
    words = rng.integers(1, 100, size=(n, m))
    match = rng.integers(0, 2, size=(n, k, m)).astype("f")
    df = match.sum(-1) + 1
    f = {
        "common": rng.normal(size=(n, k)).astype("f"),
        "related": rng.normal(size=(n, k)).astype("f"),
        "count": rng.dirichlet(np.ones(4), size=n).astype("f"),
    }
    states = rng.random((n, m, 6, 3, 4)).astype("f")
    return prior, words, match, df, f, states


@pytest.mark.parametrize("seed", range(6))
def test_no_information_from_other_questions(seed):
    p, w, m, d, f, s = synthetic(seed)
    for mode in SCOPES:
        whole = representation(p, w, m, d, f, s, mode)
        one = representation(
            p[:1], w[:1], m[:1], d[:1], {k: v[:1] for k, v in f.items()}, s[:1], mode
        )
        np.testing.assert_allclose(whole[:1], one, rtol=1.0e-6, atol=3.0e-6)
    assert all(v.shape == p.shape for _, v in simple(p, m, d, f))


@pytest.mark.parametrize("seed", range(6))
def test_equal_observations_except_for_changed_time(seed):
    args = synthetic(seed)
    copy = [*args[:-1], args[-1].copy()]
    copy[-1][:, :, 1:3] = 0
    for mode in SCOPES:
        x = representation(*args, mode)
        y = representation(*copy, mode)
        if mode == "flow":
            assert (x != y).any()
            assert x.shape == representation(*args, "steps").shape
        else:
            np.testing.assert_array_equal(x, y)


def test_absent_required_position_prevents_completion():
    h = np.zeros((3, 512), bool)
    h[:, :2] = True
    h[2, 1] = False
    z = np.broadcast_to(-np.arange(512), (3, 512))
    targets = labels(h, np.array([2, 4, 1]), z)
    y, w = targets["finish"]
    assert y[0, 0] > 0.99 and y[0, 1] > 0.99
    np.testing.assert_allclose(y[1], 0.1 * h[1])
    np.testing.assert_allclose(y[2], h[2])
    np.testing.assert_array_equal(w, targets["large"][1])


def test_impossible_data_rejected():
    with pytest.raises(ValueError):
        term_mass(np.ones((8, 2)), np.ones((8, 3, 16)))
    with pytest.raises(ValueError):
        labels(np.ones((2, 512), bool), np.array([3, 5]), np.ones((2, 512)))
