import numpy as np
import pytest

from src.competition import Competition, lazy, replay


@pytest.mark.parametrize("seed", range(25))
def test_proof_against_exhaustive_alternatives(seed):
    rng = np.random.default_rng(seed)
    n, k = 50, 1 + seed % 9
    u = rng.integers(-8, 9, (n, k)).astype(float)
    a = u + rng.integers(-20, 4, (n, k))
    ell = -rng.integers(0, 20, (n, k))
    w, cheap, used = replay(u, a, ell)
    for i in range(n):
        actual = []

        def ask(j, i=i, actual=actual):
            actual.append(j)
            return ell[i, j]

        expected = lazy(u[i], a[i], ask)
        assert expected == (w[i], cheap[i], used[i])
        order = np.argsort(-u[i], kind="stable")
        scores = [*a[i], *(u[i] + ell[i])[order]]
        t = int(np.argmax(scores))
        assert w[i] == (t if t < k else order[t - k])
        assert cheap[i] == (t < k)
        assert actual == order[: used[i]].tolist()
        assert np.all(u[i, order[used[i] :]] <= scores[t])
        for pos, index in enumerate(actual):
            # An earlier verifier that can tie a later winning verifier must
            # still be inspected, since it would take precedence on equality.
            if u[i, index] == scores[t]:
                assert t >= k and pos <= t - k
            else:
                assert u[i, index] > scores[t]
        # Every skipped action can attain its upper limit and the incumbent still wins.
        ell[i, order[used[i] :]] = 0
        assert lazy(u[i], a[i], lambda j, i=i: ell[i, j]) == expected


def test_zero_reads_ties_and_a_change_of_decision():
    assert lazy([1.0, 2.0], [2.0, -3.0], lambda j: 1 / 0) == (0, True, 0)
    assert lazy([1.0, 2.0], [0.0, 0.0], lambda j: -1.0) == (1, False, 1)
    assert lazy([1.0, 1.0], [0.0, 0.0], lambda j: -0.5) == (0, False, 2)
    assert lazy([1.0, 1.0], [0.99, 0.99], lambda j: -0.5) == (0, True, 2)
    with pytest.raises(ValueError):
        lazy([1.0], [0.5], lambda j: 0.01)


def test_algebra():
    c = Competition(2.0, 1.0, 0.5, 1.5, 13.0, 0.5, 16.0, 6.0)
    x = np.array([[1.0, -2.0]])
    ub, k = c.proposals(x, x, x)
    assert ub[0, 0] == 3
    assert k[0, 0] > ub[0, 0]
    assert np.all((c.loss(x, x) <= 0) & (c.loss(x, x) >= -16))
    with pytest.raises(ValueError):
        c.proposals(x, x, x[:, :1])
    with pytest.raises(ValueError):
        c.loss(np.inf, x)
    with pytest.raises(ValueError):
        Competition(2.0, 1.0, 0.5, 1.5, 13.0, 0.5, 16.0, -1.0)
    with pytest.raises(ValueError):
        replay(x, x, x)
