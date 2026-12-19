from itertools import product

import numpy as np
import pytest

from src.boundaries import Decision, Ledger, minimum


def truth(x, k):
    return tuple(sorted(sorted(range(len(x)), key=lambda i: (-x[i], i))[:k]))


def proof_by_enumeration(low, high, cost, actual, depths):
    # Independent endpoint enumeration. A failure at an interior vector has an endpoint witness.
    candidates = []
    for include in product((False, True), repeat=len(cost)):
        paid = sum(v for t, v in zip(include, cost, strict=True) if t)
        choices = [
            (x,) if t else tuple(set([a, b]))
            for t, a, b, x in zip(include, low, high, actual, strict=True)
        ]
        if all(all(truth(z, k) == truth(actual, k) for k in depths) for z in product(*choices)):
            candidates.append(paid)
    return min(candidates)


@pytest.mark.parametrize("seed", range(140))
def test_certificates(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 8)
    a, s, b = np.sort(rng.integers(-2, 4, (3, n)), axis=0).tolist()
    c = rng.integers(1, 16, n).tolist()
    requests = [int(x) for x in rng.integers(0, n + 1, 5)]
    minimum_so_far = []
    for t in range(len(requests)):
        value, need = minimum(a, b, c, s, requests[: t + 1])
        assert need == tuple(sorted(set(need)))
        if t == len(requests) - 1:
            assert value == proof_by_enumeration(a, b, c, s, requests)
        minimum_so_far.append(value)
    for method in ("dual", "dual_outer", "inside", "outside", "upper", "wide", "cheap"):
        ledger = Ledger(a, b, c, method)
        history = []

        def ask(i, history=history):
            assert i not in history
            history.append(i)
            return s[i]

        for j, k in enumerate(requests):
            dec = ledger.view(k, ask)
            assert dec.members == truth(s, k)
            assert dec.reads == len(history)
            assert dec.paid == sum(c[i] for i in history)
            assert dec.paid >= minimum_so_far[j]
            if method in ("dual", "dual_outer"):
                assert dec.paid <= 2 * dec.dual <= 2 * minimum_so_far[j]
                assert min(ledger.left) >= 0
            assert ledger.request(k) == dec
        assert history == ledger.opened
        assert all(
            not set(a) - set(b)
            for k, a in ledger.decisions.items()
            for m, b in ledger.decisions.items()
            if m >= k
        )


def test_tight_pair():
    for method, x in (("dual", [1, 0]), ("dual_outer", [3, 2])):
        low, high, c = [1, 0], [3, 2], [5, 5]
        ledger = Ledger(low, high, c, method)
        assert ledger.view(1, x.__getitem__).paid == 10
        assert minimum(low, high, c, x, [1])[0] == 5


def test_repeated_tie_and_abandoned_query():
    q = Ledger([3, 3], [4, 6], [1, 2])
    assert q.request(1) == 0
    assert q.request(1) == 0
    with pytest.raises(ValueError):
        q.request(2)
    with pytest.raises(ValueError):
        q.reveal(0, 5)
    with pytest.raises(ValueError):
        q.reveal(1, 3)
    q.reveal(0, 3)
    y = q.view(1, lambda j: 3)
    assert y.members == (0,)
    assert isinstance(q.request(2), Decision)
    with pytest.raises(ValueError):
        q.request(-1)


def test_mixed_groups():
    a = [-3, 0, 9, -1, -1, 3]
    b = [1, 10, 9, 10, 20, 3]
    c = [1, 4, 3, 7, 5, 9]
    x = [0, 5, 9, 9, 10, 3]
    requests = [5, 2, 4, 1, 3]
    assert proof_by_enumeration(a, b, c, x, requests) == minimum(a, b, c, x, requests)[0]
    ledger = Ledger(a, b, c)
    for k in requests:
        v = ledger.view(k, x.__getitem__)
        assert v.members == truth(x, k)


@pytest.mark.parametrize(
    "bad", [([1], [0], [1]), ([0], [1], [0]), ([], [1], [1]), ([0], [np.inf], [1])]
)
def test_bad_intervals(bad):
    with pytest.raises(ValueError):
        Ledger(*bad)
