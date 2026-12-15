"""Vary everything that should be private to the paid observation prior to a decision."""

import numpy as np
import pytest

from src.edition_review import CUTS, DEPTHS, RULES, Decide, Hist, Study, priority
from src.edition_spend import Direct, descriptors, predictions, purchases


class Changes:
    def change(self, x, rule):
        assert rule in ("tree", "linear", "blend")
        return 0.25 * x[..., 2]


def setup(seed, n):
    g = np.random.default_rng(seed)
    n0 = (n, 512)
    logits = g.standard_normal(n0)
    cost = g.integers(10, 350, size=n0)
    selection = np.argsort(-logits, axis=1, kind="stable")[:, :64]
    tokens = g.integers(21, 385, (n, 64))
    study = Study(logits, cost, selection, tokens)
    h = Hist(
        g.dirichlet(np.ones(16), size=(2, len(CUTS) + 1)),
        0.1,
        1.2,
        np.array([0.25, 0.25, 0.25, 0.15]),
    )
    return g, study, Decide(h, Changes())


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("rule", RULES)
def test_invariance(seed, rule):
    g, s, d = setup(seed, 18)
    z = g.normal(4.0, 2.0, s.tokens.shape)
    k = g.permutation(np.r_[DEPTHS, DEPTHS])
    y = d.adjust(s, z, k, rule)
    mask = np.arange(64) < k[:, None]
    u = d.adjust(s, np.where(mask, z, np.nan), k, rule)
    np.testing.assert_array_equal(y, u)
    for i in [3, 9]:
        h = d.adjust(s.subset([i]), z[[i]], k[[i]], rule)
        np.testing.assert_allclose(h, y[[i]], atol=1.0e-12)
    if rule == "raw":
        for i in range(len(k)):
            order = s.positions[i, : k[i]]
            assert np.array_equal(
                order[np.argsort(-z[i, : k[i]], kind="stable")],
                np.argsort(-y[i], kind="stable")[: k[i]],
            )
    for price in [0.0, 1.5, "discount"]:
        assert np.isfinite(priority(y, s.words, price)).all()


@pytest.mark.parametrize("seed", range(9))
def test_spend(seed, tmp_path):
    g, s, d = setup(seed, 35)
    x = descriptors(s)
    target = g.normal(size=(len(x), len(DEPTHS)))
    target[:, 0] = 0
    m = Direct.fit(x, target)
    m.dump(tmp_path / "m.npz")
    r = Direct.load(tmp_path / "m.npz")
    np.testing.assert_allclose(r.estimate(x), m.estimate(x))
    d.law.dump(tmp_path / "h.npz")
    h = Hist.load(tmp_path / "h.npz")
    v = predictions(s, h, m)
    for name in v:
        assert np.isfinite(v[name]).all()
        assert np.isclose(v[name][:, 0], 0).all()
        if name.startswith("law"):
            assert np.min(np.diff(v[name], axis=1)) >= -1.0e-10
        k = DEPTHS[1 + seed % 6]
        chosen, blocks = purchases(s, v[name], k)
        assert [b["questions"] for b in blocks] == [32, 3]
        assert all(b["bill"] <= b["cap"] for b in blocks)
        assert sum(b["cap"] for b in blocks) == s.tokens[:, :k].sum()
        assert (
            sum(b["bill"] for b in blocks) == (s.tokens * (np.arange(64) < chosen[:, None])).sum()
        )
        y = (v[name] * (DEPTHS[None] == chosen[:, None])).sum()
        assert y >= v[name][:, seed % 6 + 1].sum() - len(x) * 2.0**-20


def test_bad():
    g, s, d = setup(3, 5)
    with pytest.raises(ValueError):
        d.adjust(s, g.random((5, 64)), np.zeros(5), "raw")
    with pytest.raises(ValueError):
        purchases(s, np.ones((5, 9)), 6)
    with pytest.raises(ValueError):
        Study(s.prior, s.words, s.positions, s.tokens * 0)
