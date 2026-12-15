from fractions import Fraction

import numpy as np
import pytest

from experiments.hop_eval import Evidence
from experiments.whole_language import measures, order, required
from src.index import BM
from src.price_path import Inspector, ordered, quantize
from src.whole_rank import block, box, cheap_signals, intercept, local_maxsim, project


@pytest.mark.parametrize("seed", range(65))
def test_endpoint_formula(seed):
    r = np.random.default_rng(seed)
    n = 2 + seed % 17
    k = r.integers(1, n + 1)
    c = quantize(np.log(r.integers(1, 32, n)))
    x = r.integers(-4, 7, (5, n)).astype("f")
    y = r.integers(-7, 8, (5, n)).astype("f")
    cap = [0.0, 0.5, 2.0, 4.0, 8.0][seed % 5]
    low, high = box(x, cap)
    a = project(x, y, cap)
    assert np.array_equal(a, intercept(np.clip(y, x - cap, x + cap)))
    first = order(a)
    last = order(a - c)
    use = required(first, a, high, low == high, k) | required(last, a - c, high - c, low == high, k)
    for i in range(len(x)):
        selected = []

        def oracle(idx, i=i, selected=selected):
            selected.extend(idx)
            return a[i, idx]

        reader = Inspector(low[i], high[i], c, k, 1)
        plan = reader.finish(oracle)
        assert sorted(selected) == np.flatnonzero(use[i]).tolist()
        assert np.array_equal(plan.open(0)[0], first[i, :k])
        assert np.array_equal(plan.open(1)[0], last[i, :k])


@pytest.mark.parametrize("seed", range(28))
def test_candidate_locality(seed):
    rng = np.random.default_rng(seed)
    docs = ["A long word", "The only word", "longer day", "A question"]
    questions = ["a word", "a temper and a word", "another question"]
    s1, s2 = rng.normal(size=(2, len(questions), len(docs)))
    x = cheap_signals(questions, docs, s1, s2)
    assert np.allclose(x, cheap_signals(questions, docs, s1, s2, BM(docs)))
    v = rng.normal(size=(len(questions), len(docs), 32)).astype("f2")
    ids = rng.choice(len(docs), size=3, replace=False)
    qs = rng.integers(0, len(questions), size=3)
    for key in ("base", "plain", "full", "no_size", "late"):
        truth = block(x, v, key)[qs, ids]
        gathered = block(x[qs, ids], v[qs, ids], key)
        np.testing.assert_array_equal(truth, gathered)
        for i in range(3):
            assert np.array_equal(
                gathered[i], block(x[qs[i], ids[i : i + 1]], v[qs[i], ids[i : i + 1]], key)[0]
            )
    assert np.array_equal(block(x, None, "base"), x)
    with pytest.raises(ValueError):
        local_maxsim(v[..., :9])
    with pytest.raises(ValueError):
        block(x, v, "unknown")


@pytest.mark.parametrize("seed", range(30))
def test_counts_with_duplicate_evidence(seed):
    rng = np.random.default_rng(seed)
    n = 620
    x = dict(docs=[" w" * int(r) for r in rng.integers(1, 230, n)])
    y = dict(
        hops=[2, 2, 3],
        target=[[0, 1], [1, 2], [0, 2, 3]],
        strict=[[3], [7], [], [620 - 1]],
        aligned=[[3, 7], [7], [18], []],
    )
    d = Evidence(x, y)
    a = order(rng.random((3, n)))
    if seed % 3 == 0:
        a[0] = np.roll(a[0], -np.flatnonzero(a[0] == 7)[0])
    metrics = measures(d, a, a, d.lengths, np.ones_like(a, bool), rng.integers(1, 8, n))
    ref = d.evaluate(a)
    for k in ref:
        assert np.array_equal(metrics["p" + str(k)], ref[k]["complete"])
    assert np.array_equal(metrics["fraction8"], ref[8]["fraction"])
    assert np.array_equal(metrics["words8"], ref[8]["words"])
    for row, h in enumerate(y["target"]):
        j = 0
        total = 0
        seen = set()
        for i in a[row, :32]:
            nxt = d.lengths[i]
            if total + nxt > 1024:
                break
            j += 1
            total += nxt
            seen.add(i)
        assert j == metrics["shown"][row]
        assert total == metrics["words"][row]
        assert all(seen.intersection(y["aligned"][t]) for t in h) == metrics["w1024"][row]


def test_numerical_contract():
    assert np.all(np.diff(intercept(np.arange(-50, 50))) >= 0)
    with pytest.raises(ValueError):
        box([1, 2], -0.1)
    with pytest.raises(ValueError):
        box([1, np.nan], 1.0)
    a = quantize([-0.5, -1, -1.5])
    c = quantize([2, 0, 1])
    assert ordered(a, c, 2, Fraction(1, 4)).tolist() == [0, 1]
