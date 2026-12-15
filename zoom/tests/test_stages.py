import numpy as np
import pytest

from src.stages import replay, solve


@pytest.mark.parametrize("seed", range(4))
def test_best_first_robust_ties(seed):
    rng = np.random.default_rng(seed)
    prior = rng.integers(-2, 6, size=(400, 9))
    cheap = -rng.integers(0, 5, size=prior.shape)
    large = -rng.integers(0, 5, size=prior.shape)
    use = rng.random(prior.shape) > 0.4
    w, n, m = replay(prior, cheap, large, use)
    assert np.all(n >= m)
    for i in range(len(prior)):
        seen = set()

        def first(j, i=i, seen=seen):
            assert j not in seen
            seen.add(j)
            return cheap[i, j], use[i, j], ("early", j)

        def last(j, i=i, seen=seen):
            assert j in seen and use[i, j]
            return large[i, j], ("late", j)

        j, payload, small_calls, big_calls = solve(prior[i], first, last)
        assert j == w[i] and small_calls == n[i] and big_calls == m[i]
        assert payload == ("late" if use[i, j] else "early", j)
    with pytest.raises(ValueError):
        solve([0.1], lambda j: (0.1, True, None), lambda j: (0.0, None))
