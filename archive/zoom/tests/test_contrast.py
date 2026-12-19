import numpy as np
import pytest

from src.contrast import complete, solve


@pytest.mark.parametrize("shape", ["clip", "tanh", "soft"])
@pytest.mark.parametrize("width", [1, 2, 4, 11])
def test_arbitrary_offsets(shape, width):
    rng = np.random.default_rng(width)
    for i in [0.0, 1.5, 4.0, 7.0]:
        prior = -np.sort(rng.integers(-9, 9, size=(240, width)), axis=1).astype(float)
        score = rng.normal(size=prior.shape) * 10
        m = rng.integers(1, width + 1, size=len(score))
        seen = np.zeros_like(score)

        def read(r, c, m=m, seen=seen, score=score):
            assert (c < m[r]).all()
            seen[r, c] += 1
            return score[r, c]

        result = solve(prior, m, read, i, 1.3, shape)
        ref = complete(prior, score, m, i, 1.3, shape)
        z = complete(prior, score + rng.normal(size=(len(score), 1)) * 70, m, i, 1.3, shape)
        assert np.array_equal(ref, result.winner)
        assert np.array_equal(ref, z)
        assert np.array_equal(result.reads, seen.sum(1))
        assert not np.any(seen > 1) and not np.any(result.reads == 1)
        assert np.all(result.upper_gap >= 0.0)


def test_exact_gap_and_incomplete_verdict():
    b = np.array([[3.0, 2.0, 1.0], [2.0, 1.5, 1.0], [3.0, 1.0, 0.0]])
    z = solve(b, [3, 3, 1], lambda r, c: c * 2, 1.0, 1.0)
    assert np.array_equal(z.reads, [0, 2, 0])
    assert np.array_equal(z.winner, [0, 1, 0])
    with pytest.raises(ValueError):
        solve(b, [3, 3, 1], lambda r, c: c * np.nan, 2.0, 1.0)
