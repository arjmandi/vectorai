import numpy as np
import pytest
from scipy.special import expit

from src.audit_policy import steps, trace
from src.stop_bins import fit
from src.stop_curve import dynamic
from src.stop_infer import Net
from src.stop_path import heuristics, response, walk


def dataset(seed):
    g = np.random.default_rng(seed)
    n, m = 53, 8
    head = g.normal(size=(n, m, 6)).astype("f")
    head[..., 0] = 0
    head[..., 1] = 2
    raw = g.normal(size=(n, m, 5)).astype("f")
    raw[..., 0] = 0
    raw[..., 1] = 3
    a = dict(
        prior=g.normal(size=(n, m)).astype("f"),
        head=head,
        lead=np.full(n, 2030),
        question=g.integers(3, 18, n),
        lengths=g.integers(10, 280, (n, m)),
        initial=g.integers(40, 200, (n, m)),
        last=g.integers(10, 60, (n, m)),
        starts=g.integers(2, 50, (n, m)),
        ends=g.integers(55, 75, (n, m)),
    )
    need = g.random((n, m)) < 0.15
    need[np.arange(n), g.integers(0, m, n)] = True
    return g, n, m, a, raw, need


class Mock:
    def predict(self, x, **kw):
        return x[:, -1] + x[:, 4]


@pytest.mark.parametrize("seed", range(80))
def test_visible(seed):
    g, n, m, a, raw, need = dataset(seed)

    def buy(i, j):
        return raw[i, j]

    est = Mock() if seed % 2 else None
    t = walk(a, buy, est)
    if est is not None:
        z = trace(a, buy, model=est)
        np.testing.assert_array_equal(t.order, z.order)
        np.testing.assert_array_equal(t.offer[:, 1:], z.offer[:, 1:])
    y = response(t.order, need)
    optional = np.any(np.take_along_axis(need, t.order, 1)[:, 1:], axis=1)
    np.testing.assert_array_equal(y["next"].sum(1), optional)
    np.testing.assert_allclose(y["clairvoyant"].sum(1), optional.astype(float), atol=2e-7)
    vals = heuristics(t.x)
    q = np.minimum.accumulate(vals["gap_0.5"], axis=1)
    step = steps(t.order, np.column_stack([np.ones(n), q]), 1)
    cut = g.integers(0, step.max() + 1)
    limited = step <= cut

    def read(i, j):
        assert np.all(limited[i, j])
        return raw[i, j]

    def decide(x, i, k):
        np.testing.assert_array_equal(x, t.x[i, k - 1])
        return limited[i, t.order[i, k]]

    part = walk(a, read, est, decide)
    np.testing.assert_array_equal(part.mask, limited)
    assert sum(part.counts) == limited.sum()


@pytest.mark.parametrize("seed", range(50))
def test_empirical_tree(seed):
    g, n, m, a, raw, need = dataset(seed)
    t = walk(a, lambda i, j: raw[i, j])
    y = response(t.order, need)["next"]
    tree = fit(t.x, y, int(g.integers(2, 9)))
    values, risk = tree.predict(t.x)
    assert not risk.any()
    paths = tree.visits(t.x)[0]
    np.testing.assert_array_equal(tree.work, np.bincount(paths.ravel()))
    np.testing.assert_allclose(tree.benefit, np.bincount(paths.ravel(), weights=y.ravel()))
    for p in [0.01, 0.154, 0.349, 0.513]:
        use = dynamic(tree.parent, tree.benefit, tree.work, p)[1]
        np.testing.assert_array_equal(use[paths], values["curve"] > p)
    unseen, _ = tree.predict(g.normal(size=t.x.shape) * 20)
    for v in unseen.values():
        assert np.all((v >= 0) & (v <= 1)) and (np.diff(v, axis=1) <= 0).all()


@pytest.mark.parametrize("seed", range(10))
def test_batch_independent(seed):
    g = np.random.default_rng(seed)
    v = g.normal(size=(95, 7, 143)).astype("f")
    state = {"center": g.normal(size=143), "spread": np.ones(143)}
    for j, k, h in [(0, 143, 64), (2, 64, 64), (4, 64, 1)]:
        state[f"score.{j}.weight"] = g.normal(size=(h, k)) / np.sqrt(k)
        state[f"score.{j}.bias"] = g.normal(size=h)
    net = Net.from_state("hazard_square" if seed % 2 else "next", state)
    y = net.evaluate(v)
    assert (np.diff(y, axis=1) <= 0).all()
    active = np.arange(len(v))
    prev = None
    for j in range(v.shape[1]):
        prev = net.advance(v[active, j], prev)
        np.testing.assert_array_equal(expit(prev), y[active, j])
        keep = g.random(len(active)) < 0.7
        active = active[keep]
        prev = prev[keep]


def test_crosscheck_float_training():
    torch = pytest.importorskip("torch")
    from src.stop_net import MODES, Forecast

    torch.manual_seed(127)
    x = torch.randn(31, 7, 147)
    for mode in MODES:
        f = Forecast(147, mode)
        f.normalize(x)
        h = Net.from_state(mode, {k: v.detach().numpy() for k, v in f.state_dict().items()})
        with torch.no_grad():
            y = f(x).cummin(1).values.sigmoid()
            prev = None
            for j in range(x.shape[1]):
                prev = f.one(x[:, j], prev)
                torch.testing.assert_close(prev.sigmoid(), y[:, j])
        np.testing.assert_allclose(h.evaluate(x.numpy()), y.numpy(), atol=2e-6)
