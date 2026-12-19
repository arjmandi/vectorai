from dataclasses import replace
from itertools import chain

import numpy as np
import pytest

from src.oregano_answer import RULES, decide
from src.oregano_field import Law


def tiny(seed, n=7):
    rng = np.random.default_rng(seed)
    q = np.array([0, n, n, n + max(0, n - 2)], "i")
    positions = np.r_[np.arange(n), np.arange(2, n)].astype("i") * 2
    allw = rng.integers(1, 4, n, dtype="i")
    words = allw[positions // 2]
    allowed = (rng.random((n, 2)) < 0.8)[positions // 2]
    scores = rng.integers(-4, 3, (len(positions), 4)) * 0.5
    bias = rng.integers(-3, 4, (3, 7)) * 0.5
    bias[:, 0] = 0
    return Law(positions, words, allowed, q, scores, bias, 4)


def paths(law, i):
    left, r = law.ptr[i : i + 2]

    def walk(t, remain):
        yield ()
        if remain:
            for a in range(t, r):
                for b in range(a, r):
                    if (
                        law.mask[a, 0]
                        and law.mask[b, 1]
                        and law.words[a : b + 1].sum() <= law.limit
                    ):
                        for after in walk(b + 1, remain - 1):
                            yield ((a, b), *after)

    return list(walk(left, 6))


def event_mask(t, n):
    g = np.zeros((n, 4))
    if t:
        for i, (a, b) in enumerate(t):
            g[a, 0 if i == 0 else 2] = 1.0
            g[b, 1 if i + 1 == len(t) else 3] = 1.0
    return g


def order(t):
    return tuple(chain.from_iterable((b, a) for a, b in reversed(t)))


def test_all_sets_ties_gradients_visibility_and_independent_means():
    for seed in range(10):
        law = tiny(seed)
        if seed == 0:
            law = replace(
                law, scores=0 * law.scores, mask=np.ones_like(law.mask), bias=0 * law.bias
            )
        d = law.solve()
        assert law.check(d) < 1e-12
        screens = np.array(
            [[[0, 2], [4, 9], [11, 13]], [[0, 14], [-1, -1], [-1, -1]], [[-1, -1]] * 3]
        )
        v = law.visibility(screens)
        g = np.zeros_like(law.scores)
        m = np.zeros_like(law.scores)
        for i in range(len(law.bias)):
            options = paths(law, i)
            mask = np.stack([event_mask(t, len(law.scores)) for t in options])
            count = np.array(list(map(len, options)))
            selected = (mask * law.scores).sum(1)
            raw = selected.sum(1) + law.bias[i, count]
            indep = selected[:, :2].sum(1) + selected[:, 2:].sum(1) / np.maximum(1, count - 1)
            w = np.exp(raw)
            p = w / w.sum()
            assert np.isclose(d.logz[i], np.log(w.sum()), atol=1e-12, rtol=0.0)
            g += (p @ mask.reshape(len(p), -1)).reshape(g.shape)
            m += ((p / np.maximum(count, 1)) @ mask.reshape(len(p), -1)).reshape(g.shape)
            assert np.allclose(d.prob[i], np.bincount(count, p, minlength=7), atol=1e-12, rtol=0.0)
            for h, screen in enumerate(screens):
                shows = [
                    all(
                        any(x <= law.position[a] <= law.position[b] < y for x, y in screen)
                        for a, b in t
                    )
                    for t in options
                ]
                assert np.allclose(v[h, i], np.bincount(count, w * shows, minlength=7), rtol=1e-12)
            for k in range(1, 7):
                avail = np.flatnonzero(count == k)
                for data, best, path in ((raw, d.best, d.path), (indep, d.separate, d.independent)):
                    if len(avail):
                        top = min(avail, key=lambda j: (-data[j], order(options[j])))
                        assert abs(best[i, k] - data[top]) < 1e-12
                        assert tuple(map(tuple, path[i, k - 1, :k])) == options[top]
                    else:
                        assert np.isneginf(best[i, k])
        assert np.allclose(d.grad, g, rtol=0.0, atol=1e-12)
        assert np.allclose(d.mean, m, rtol=0.0, atol=1e-12)


def test_pool_and_decisions_on_repeated_crops():
    for seed in range(20):
        law = tiny(seed, 5)
        d = law.solve()
        c = dict(zip(RULES, decide(law, d, 2), strict=True))
        proposals = {}
        scores = []
        separate = []
        for i in (0, 2):
            for k in range(1, 7):
                if np.isfinite(d.best[i, k]):
                    unit, _, _ = law.score(i, d.path[i, k - 1, :k])
                    proposals[unit] = 0.0
            for t in paths(law, i):
                if not t:
                    continue
                unit, s, ind = law.score(i, np.asarray(t))
                scores.append((s, unit))
                count, empty = law.constant()
                separate.append((empty[i] + 0.5 * law.bias[i, len(t)] + 0.125 * ind, unit))
        if not scores:
            assert all(not x.unit for x in c.values())
            continue
        for i in (0, 2):
            for t in paths(law, i):
                if t:
                    u, s, _ = law.score(i, np.asarray(t))
                    if u in proposals:
                        proposals[u] += np.exp(s - d.logz[i]) * 0.5
        assert np.isclose(c["pool"].normalized, np.log(max(proposals.values())))
        assert np.isclose(proposals[c["pool"].unit], max(proposals.values()))
        assert c["mode"].raw == max(scores)[0]
        assert abs(c["independent"].normalized - max(separate)[0]) < 1e-12


def test_empty_masks_limits_and_bad_shapes():
    law = tiny(123)
    x = replace(law, mask=np.zeros_like(law.mask))
    d = x.solve()
    assert x.check(d) == 0 and not d.grad.any()
    assert all(not t.unit for t in decide(x, d, 2))
    empty = tiny(0, 0)
    assert empty.check(empty.solve()) == 0
    for bad in (
        replace(law, words=-law.words),
        replace(law, ptr=np.array([0, 5, 4, len(law.words)])),
        replace(law, bias=law.bias + 1),
        replace(law, limit=0),
    ):
        with pytest.raises(ValueError):
            bad.solve()
    with pytest.raises(ValueError):
        law.visibility(np.array([[[0, 4], [4, 9], [-1, -1]]]))
