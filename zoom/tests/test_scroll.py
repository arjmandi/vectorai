import numpy as np
import pytest

from src.scroll import address_truth, signal, solve


def check(n, cap, data, plan):
    z = data[0].copy()
    total = [z]
    for j in range(1, len(cap)):
        z = data[j] + np.array(
            [np.max(z[s : s + cap[j] - cap[j - 1] + 1]) for s in range(len(data[j]))]
        )
        total.append(z)
    assert plan.optimum == z.max() == plan.credit.sum()
    pos = int(z.argmax())
    for i in range(len(cap) - 1, -1, -1):
        assert plan.start[i] == pos
        assert data[i][pos] == plan.credit[i]
        assert data[i].max() == plan.best[i]
        assert data[i].argmax() == plan.free[i]
        if i:
            pos += int(total[i - 1][pos : pos + cap[i] - cap[i - 1] + 1].argmax())
    delta = plan.spans(cap)
    assert delta[:, 0].min() >= 0 and delta[:, 1].max() <= n
    assert np.all(np.diff(delta[:, 0]) <= 0) and np.all(np.diff(delta[:, 1]) >= 0)


@pytest.mark.parametrize("seed", range(200))
def test_ragged(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 51))
    cap = np.unique(rng.integers(1, n + 1, 6))
    data = [rng.integers(-2, 4, n + 1 - w) for w in cap]
    jumps = [np.stack((np.arange(len(v)), np.diff(v, prepend=0)), 1) for v in data]
    for dense in (True, False):
        out = signal(n, cap, jumps, dense)
        check(n, cap, data, out)
        if not dense:
            assert np.all(out.states <= np.cumsum(out.events) - np.arange(len(cap)))


@pytest.mark.parametrize("seed", range(300))
def test_items(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 52))
    cap = np.unique(rng.integers(1, n + 1, 7))
    spans = np.sort(np.sort(rng.integers(0, n, (rng.integers(0, 51), 2)), 0), 1) + [0, 1]
    mass = rng.integers(-10, 10, len(spans))
    targets = []
    for w in cap:
        s = np.arange(n + 1 - w)[:, None]
        targets.append(((spans[None, :, 0] >= s) & (spans[None, :, 1] <= s + w)) @ mass)
    for dense in (True, False):
        a = solve(n, cap, spans, mass, dense)
        check(n, cap, targets, a)
        if not dense:
            assert np.all(a.states <= np.cumsum(a.events) - np.arange(len(cap)))


@pytest.mark.parametrize("seed", range(60))
def test_groups(seed):
    rng = np.random.default_rng(seed)
    p = np.r_[0, rng.integers(1, 6, 12).cumsum()]
    n = p[-1]
    cap = np.unique(rng.integers(1, n + 1, 5))
    groups = [rng.integers(0, len(p) - 1, size=rng.integers(0, 6)) for _ in range(4)]
    targets = []
    for w in cap:
        targets.append(
            np.array(
                [
                    sum(any(s <= p[j] and p[j + 1] <= s + w for j in g) for g in groups)
                    for s in range(n - w + 1)
                ]
            )
        )
    check(n, cap, targets, address_truth(p, cap, groups, False))
    check(n, cap, [(a == 4).astype(int) for a in targets], address_truth(p, cap, groups, True))


def test_large_and_bad():
    a = solve(100000000, [1, 35, 100, 100000000], [[23, 24], [56, 91]], [5, 11])
    assert a.optimum == 43 and a.states.sum() <= 50
    for args in [
        ([2, 10], [[0, 5]], [2**62]),
        ([0, 5], [[3, 4]], [2]),
        ([5, 7], [[6, 7], [1, 8]], [0, 2]),
        ([3, 5], [[0, 15]], [-3]),
    ]:
        with pytest.raises(ValueError):
            solve(10, *args)
    with pytest.raises(ValueError):
        signal(8, [1], [[[5, 1], [4, -1]]])
    with pytest.raises(ValueError):
        signal(4, [2], [[[3, 1]]])
    with pytest.raises(ValueError):
        solve(10, [1], [[2, 6]], [0.5])
