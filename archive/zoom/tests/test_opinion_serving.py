from types import SimpleNamespace

import numpy as np
import pytest

from src.clause_bert import Work
from src.obligation import odds
from src.opinion_serving import check_observations, specialize


@pytest.mark.parametrize("seed", range(77))
def test_limited(seed):
    g = np.random.default_rng(seed)
    n, m = g.integers(1, 8, size=2)
    b = SimpleNamespace(ptr=np.arange(n + 1) * 2, keys=tuple(map(str, range(m))))

    class Sub:
        ptr = b.ptr
        keys = b.keys

        def __len__(self):
            return n

    book = Sub()
    active = g.uniform(size=(n, m)) < 0.32
    work = [
        Work(list(range(10)), 1, i, j, [(1, 2 * i), (2, 2 * i + 1)])
        for i in range(n)
        for j in range(m)
    ]
    score = g.uniform(0.001, 0.99, size=(n, m, 4))
    calls = []

    def net(batch):
        assert len(batch) <= 4
        for w in batch:
            assert active[w.doc, w.topic]
            calls.append((w.doc, w.topic))
        return np.full((len(batch), 3), 1 / 3.0), np.stack([score[w.doc, w.topic] for w in batch])

    x, c, t = specialize(book, work, active, net)
    assert c == len(calls) == active.sum()
    assert t == 10 * c
    assert len(set(calls)) == c
    for i, j in calls:
        np.testing.assert_array_equal(x.score[i * 2 : i * 2 + 2, j], odds(score[i, j, 1:3]))
    y = {k: x.score for k in ("prob", "p", "q")}
    y.update(guess=x.guess, mentioned=x.mention, positive=x.sign)
    other = {k: value.copy() for k, value in y.items()}
    for value in other.values():
        idx = active if len(value) == n else np.repeat(active, 2, axis=0)
        value[~idx] = 85
    assert check_observations(book, active, y, other) == (0, 0.0)
    assert (x.guess == 0).all()
    if c:
        with pytest.raises(ValueError):
            specialize(book, [], active, net)
    with pytest.raises(ValueError):
        specialize(book, work, active.astype(float), net)
