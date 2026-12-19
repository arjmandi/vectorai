import numpy as np
import pytest

from src.access_rank import DEPTHS, DIRECT, FEES, SIZES, Policy, Stage, blocks, buy, choose, invoice


class Fake:
    def predict(self, x, **kw):
        assert np.isfinite(x).all()
        return x[:, -1] + x[:, 0]


def case(n, seed):
    g = np.random.default_rng(seed)
    xx = g.normal(size=(n, 32, 3))
    return Stage(
        np.vstack([g.permutation(40)[:32] for _ in range(n)]),
        g.integers(16, 385, (n, 32)),
        g.dirichlet(np.ones(33), n),
        g.normal(size=(n, 32)),
        xx,
        Fake(),
        g.dirichlet(np.ones(16), 5),
        g.dirichlet(np.ones(16), 5),
        g.integers(0, 4, (n, 32)),
    ), g.normal(6, 2, (n, 32))


@pytest.mark.parametrize("seed", range(64))
def test_no_overrun_or_double_purchase(seed):
    stage, ans = case(51 + seed % 9, seed)
    g = np.random.default_rng(seed + 100)
    ratio = g.choice([0.25, 0.5, 0.75, 1.0])
    seen = np.asfortranarray(np.zeros_like(ans, bool))
    power = g.choice(FEES)
    for i in range(1, 5):
        rate = g.integers(0, 12, ans.shape)
        extra = choose(rate, stage.fee, seen, ratio, power, i, 4)
        for k, r in enumerate(blocks(len(ans))):
            denom = stage.fee[r] ** power
            original = seen[r].ravel()
            votes = (rate[r] / denom).ravel()
            budget = invoice(stage.fee, ratio)[k] * i // 4
            costs = stage.fee[r].ravel()
            left = budget - costs[original].sum()
            picked = []
            for j in sorted(np.flatnonzero(~original), key=lambda j: -votes[j]):
                if left >= costs[j]:
                    left -= costs[j]
                    picked.append(j)
            assert sorted(picked) == np.flatnonzero(extra[r]).tolist()
        seen |= extra


@pytest.mark.parametrize("seed", range(36))
def test_reply_only_after_selection(seed):
    stage, ans = case(3, seed + 21)
    who = ["prior", "spot", "unmoved"][seed % 3]
    law = SIZES[seed % 2]
    depth = DEPTHS[seed % len(DEPTHS)]
    policy = Policy(who, law, FEES[(seed // 2) % 4], 4, depth)
    assert Policy.parse(policy.encode()) == policy
    history = []

    def answer(mask):
        history.append(mask)
        return ans[mask]

    paid, v, work = buy(stage, policy, 0.5, answer)
    assert sum(work) == paid.sum() and np.array_equal(sum(h.astype(int) for h in history), paid)
    top = stage.order(v, paid, law, depth)
    other = ans.copy()
    other[~paid] = -1e8
    seen, out, _ = buy(stage, policy, 0.5, lambda mask: other[mask])
    assert np.array_equal(seen, paid)
    assert np.array_equal(top, stage.order(out, paid, law, depth))
    assert np.array_equal(top, stage.order(other, paid, law, depth))
    assert np.all(np.isnan(out[~paid]))
    assert np.allclose(stage.revised(v, paid, law).sum(1), 1)


@pytest.mark.parametrize("name", [*DIRECT, "spot", "area", "gauss2", "coarse", "end", "mid"])
def test_buyer_same_under_grouping(name):
    x, _ = case(5, 37)
    a = x.bids(name, "pooled")
    b = x.subset(slice(2, 4)).bids(name, "pooled")
    assert a.shape == (5, 32) and np.all(a >= 0)
    np.testing.assert_allclose(a[2:4], b, atol=1.0e-13)


def test_tie_paid_precedence():
    x, y = case(1, 3)
    y.fill(-1000)
    seen = np.zeros_like(y, bool)
    seen[0, 7:9] = True
    assert set(x.order(y, seen, "pooled", "paid")[0, :2]) == {7, 8}
    assert np.array_equal(x.order(y, seen, "pooled", "paid")[0, 2:9], np.arange(7))
    with pytest.raises(ValueError):
        x.bids("wrong", "pooled")
    with pytest.raises(ValueError):
        choose(y, x.fee, np.ones_like(seen), 0.5, 1.0)
