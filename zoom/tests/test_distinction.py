from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import softmax

from src.distinction import (
    CAPS,
    MODES,
    Market,
    Policy,
    candidates,
    choose,
    comparison,
    prepare,
    price,
    validation,
    write,
)
from src.distinction import test_set as policies
from src.landmarks import Dictionary


@pytest.mark.parametrize("seed", range(10))
def test_flow(seed):
    r = np.random.default_rng(seed)
    n = 2 + seed
    z = r.uniform(0, 8, (n, n))
    j = seed % n
    h = r.normal(size=(19, n))
    p = softmax(z, axis=1)[:, j]
    f = price(h, j, p, "joint")
    e = price(h, j, p, "first")
    for d, actual, bound in zip(h, f, e, strict=True):
        alt = z.copy()
        alt[:, j] += d
        assert comparison(alt) - comparison(z) == pytest.approx(actual, abs=1e-12)
        assert -1e-12 <= bound - actual <= np.sum(d * d) / 8 + 1e-11
    t = 1e-5
    np.testing.assert_allclose(
        (price(t * h, j, p, "joint") - price(-t * h, j, p, "joint")) / (2 * t), e, atol=1e-9
    )
    assert np.all(price(h, j, p, "own") == h[:, j])


def book(seed):
    r = np.random.default_rng(seed)
    docs = [
        "green hand window night fox gold bright pink orange garden".split(),
        "iron garden green bright boy the box cloud rain window".split(),
        "gold hand fox fresh energy fruit orange tree star".split(),
    ]
    lines = []
    groups = []
    for d in docs:
        row = [" ".join(r.choice(d, size=r.integers(1, 38))) for _ in range(30)]
        row.append("I")
        groups.append((len(lines), len(lines) + len(row)))
        lines.extend(row)
    data = Dictionary.build([" ".join(lines[a:b]) for a, b in groups])
    n = len(lines)
    obj = SimpleNamespace(
        cost=np.array([len(lne.split()) for lne in lines]),
        ranges=groups,
        dictionary=data,
        counts=data.queries(lines),
        forecast=r.random((len(data.keys), 2)),
        prior=r.normal(size=n),
    )
    forecasts = {name: r.normal(size=(n, 3)) for name in ("effect", "match", "empty")}
    return prepare(obj, forecasts)


@pytest.mark.parametrize("seed", range(4))
def test_update_by_unit(seed):
    items = book(seed)
    m = Market(items)
    for k in range(9):
        j = k % len(items)
        mark = m.loglik
        c = items[j]
        legal = np.flatnonzero(~m.on[j] & (c.costs + m.used[j] <= 144))
        gain = np.zeros(len(c.costs))
        for t in legal:
            sel = m.on[j].copy()
            sel[t] = True
            z = m.logits.copy()
            z[:, j] = c.verify(sel)
            gain[t] = comparison(z) - mark
        before = m.on[j].copy()
        method = Policy("effect", 0.5)
        assert m.propose(j, 0, 144, method)
        picked = np.flatnonzero(m.on[j] ^ before).item()
        assert gain[picked] == pytest.approx(m.loglik - mark)
        assert np.allclose(m.logits[:, j], c.verify(m.on[j]))
    costs = np.concatenate([c.costs for c in items])
    for name in MODES:
        s, a = write(items, Policy("match", 1.0, name))
        assert np.all(s[:-1] <= s[1:]) and max(r["error"] for r in a) < 1e-9
        assert (s @ costs <= len(items) * np.array(CAPS)).all()
        for c in items:
            for tier, cap in zip(s, CAPS, strict=True):
                used = tier[c.lo : c.hi]
                assert used @ c.costs <= cap
                assert (c.costs[~used] > cap - used @ c.costs).all()


def test_selection():
    assert len(validation()) == 18
    assert len(candidates(True)) == 6 and len(candidates(False)) == 8
    v = {k: dict(top=0.5, rougeL=0.125) for k in (*validation(), "specialist")}
    a, b = choose(v)
    assert (a, b) == (candidates(False)[0], candidates(True)[0])
    v[a]["top"] = 1
    v[a]["rougeL"] = 0.1219
    aa, bb = choose(v)
    assert aa != a and bb == b
    answers = policies(a, b)
    assert set(answers) >= set((a, b))
    with pytest.raises(ValueError):
        policies(b, a)
    with pytest.raises(ValueError):
        Policy("match", -1.0).checked()
