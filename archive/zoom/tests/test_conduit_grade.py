from types import SimpleNamespace

import numpy as np
import pytest

from src.capacity import VOTES
from src.conduit_grade import attribution, event_data, substitution, substitutions
from src.conduit_policy import MAIN, OLD, RANK, RETURN, ROUTES, TRIALS


def test_additive_values():
    x = np.arange(13)
    y = {OLD: x, MAIN: x + 3, RETURN: x - 3, RANK: x + 7}
    effects = substitution(y)
    np.testing.assert_array_equal(effects["total"], 3)
    np.testing.assert_array_equal(effects["interaction"], -1)
    np.testing.assert_array_equal(effects["quotation"], -3.5)
    np.testing.assert_array_equal(effects["allocation"], 6.5)
    y[RETURN] = x[1:]
    with pytest.raises(ValueError):
        substitution(y)


def test_controlled_groups():
    a = np.zeros((4, 16))
    b = a.copy()
    b[:, 0] = 1
    old = np.array([0, 0, 1, 1], np.uint8)
    new = np.array([0, 1, 0, 1], np.uint8)
    x = SimpleNamespace(n=4, quality=a)
    y = SimpleNamespace(n=4, quality=b)
    rows = list(substitutions(x, y, old, new, old, new))
    np.testing.assert_array_equal([r["n"] for r in rows], 1)
    np.testing.assert_array_equal([r["current"] for r in rows], [1, 0, 1, 0])
    np.testing.assert_array_equal([r["returned"] for r in rows], [1, 1, 0, 0])
    with pytest.raises(ValueError):
        list(substitutions(x, y, old, new, old, old))


@pytest.mark.parametrize("trial", list(TRIALS))
def test_compare_expanded(trial):
    rng = np.random.default_rng(8149)
    n = 21
    ix = rng.integers(0, 5, n)
    ix[:5] = np.arange(5)
    book = SimpleNamespace(
        n=n,
        article=ix,
        quality=rng.random((n, 16)),
        truth=rng.random((n, 16)) > 0.7,
        flags=rng.random((n, 4)) > 0.4,
    )
    code = rng.integers(0, 8, (len(VOTES), n, 9), dtype=np.uint8) * 2
    code[:, :, 1:] += 1
    order = np.stack([np.argsort(np.sort(rng.random((n, 8)), axis=1).ravel()) for _ in ROUTES])
    event = dict(code=code, order=order)
    idx, c, budget = event_data(event, trial)
    w = np.vstack((np.ones(5, int), rng.integers(0, 4, (15, 5))))
    shifts = attribution(book, event, trial, w)
    i = np.arange(n)

    def cost(u, k):
        f = book.quality[i, c[i, k]] * u[ix]
        s = book.truth[i, c[i, k]] * u[ix]
        return np.array([k @ u[ix], f.sum(), s.sum(), f @ book.flags[:, 2], f @ book.flags[:, 3]])

    depth = np.bincount(idx[: n * budget // 16] // 8, minlength=n)
    for row, delta in zip(w, shifts, strict=True):
        use = np.repeat(idx, row[ix[idx // 8]])[: row[ix].sum() * budget // 16]
        start = cost(row, np.zeros(n, dtype=int))
        for token in use:
            before = np.zeros(n, dtype=int)
            before[token // 8] = token % 8
            after = before.copy()
            after[token // 8] += 1
            start += cost(np.ones(5, int), after) - cost(np.ones(5, int), before)
        np.testing.assert_allclose(delta, start - cost(row, depth), rtol=0, atol=1e-10)
    event["order"] = order[:, ::-1]
    with pytest.raises(ValueError):
        event_data(event, trial)
