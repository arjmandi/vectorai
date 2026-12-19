import numpy as np
import pytest

from src.refusal import Selective, threshold


@pytest.mark.parametrize("cut", [-np.inf, -1.0, -0.01, 0.0, 0.5, 2.0, np.inf])
def test_controlled_stop_matches_exhaustive(cut):
    rng = np.random.default_rng(2160)
    b = -np.sort(-rng.uniform(-1, 4, (200, 8)), axis=1)
    o = rng.normal(size=(200, 8, 8))
    f = Selective(0.5, 2.0, 1.0, 0.5, 0.75)
    c, n = f.replay(b, o, cut)
    s = f.scores(b, o)
    for i, prior in enumerate(b):
        seen = []

        def action(j, i=i, seen=seen):
            seen.append(j)
            return o[i, j]

        w, used = f.read(prior, action, cut)
        assert used == n[i] and seen == list(range(n[i]))
        assert w == c[i] == (s[i].argmax() if s[i].max() > cut else -1)


def test_ties_and_rejection_without_work():
    f = Selective(1.0, 4.0, 1.0, 0.5, 0.75)

    def unavailable(i):
        raise AssertionError(i)

    assert f.read([1.0, 0.0], unavailable, 1.0) == (-1, 0)
    assert f.read([0.0, 0.0], lambda j: np.zeros(8), -np.inf) == (0, 2)
    with pytest.raises(ValueError):
        f.read([0.0, 1.0], unavailable, 0.5)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2, 0.4])
def test_calibration_rank_exact_over_held_out_permutations(alpha):
    values = np.arange(100) ** 2
    count = sum(x > threshold(np.delete(values, i), alpha) for i, x in enumerate(values))
    assert count / len(values) <= alpha
    assert np.isinf(threshold([0], alpha))
    with pytest.raises(ValueError):
        threshold([], alpha)


def test_batched_live_decisions_match_replay():
    from src.library import Reader

    reader = Reader.__new__(Reader)
    reader.pages = ["number" + str(i) for i in range(8)]
    rng = np.random.default_rng(1160)
    n = 256
    b = -np.sort(-rng.uniform(-4, 3, (n, 8)), axis=1)
    ids = np.tile(np.arange(8), (n, 1))
    o = rng.normal(size=(n, 8, 8)).astype("f")
    o[:, :, 0] = 0
    o[:, :, 1] = 3
    o[:, :, 6] = 10
    f = Selective(0.9, 2.0, 1.0, 0.5, 0.75)
    c, depth = f.replay(b, o, 0.45)
    calls = np.zeros(n, int)

    def span(pairs, batch):
        x = []
        for qi, doc in pairs:
            i, j = int(qi), int(doc[-1])
            assert j == calls[i]
            calls[i] += 1
            x.append(o[i, j])
        return np.array(x)

    reader.span = span
    actual = reader.select(list(map(str, range(n))), ids, b, f, 0.45)
    assert np.array_equal([a.passage for a in actual], c)
    assert np.array_equal(calls, depth)
    assert np.array_equal([a.tokens for a in actual], 10 * depth)
    assert any(depth == 0) and any(c >= 0) and any((c < 0) & (depth > 0))
    assert all(
        a.abstained == (a.passage < 0) and (a.upper_gap is None or a.upper_gap >= 0) for a in actual
    )
