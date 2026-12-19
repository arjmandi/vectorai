"""Exhaustive segmented explanations, with replacement and with hidden mark order."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import softmax

from src.passage_paths import Paths, solve


def raw(p, r, h):
    n, t = r.shape
    for marks in combinations(range(1, t), h - 1):
        for ids in product(range(n), repeat=h):
            weight = 1.0
            left = 0
            for i, right in zip(ids, (*marks, t), strict=True):
                weight *= p[i] * np.exp(r[i, left:right].sum())
                left = right
            yield ids, weight


def exhaustive(p, r, q):
    stat = np.zeros((len(q), len(p)))
    sets = {}
    norm = np.zeros(len(q))
    exact = []
    for h in range(1, len(q) + 1):
        values = list(raw(p, r, h))
        normal = sum(y for _, y in values)
        norm[h - 1] = normal
        good = 0.0
        for seq, v in values:
            key = frozenset(seq)
            mass = q[h - 1] * v / normal
            sets[key] = sets.get(key, 0.0) + mass
            if len(key) == h and key == set(range(h)):
                good += v
            for i in seq:
                stat[h - 1, i] += v / (normal * h)
        exact.append(good)
    return sets, stat, norm, np.array(exact)


def draw(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 4
    m = 1 + (seed // 3) % 6
    k = min(4, m, n)
    p = softmax(rng.normal(size=n))
    r = rng.uniform(-1.25, 1.25, (n, m))
    q = softmax(rng.normal(size=k))
    if seed % 9 == 0:
        q[:-1] = 0
        q[-1] = 1.0
    if seed % 11 == 0:
        p.fill(1 / n)
        r.fill(0.0)
    return rng, p, r, q


@pytest.mark.parametrize("seed", range(56))
def test_law_against_every_path(seed):
    rng, p, r, q = draw(seed)
    sets, stat, norm, _ = exhaustive(p, r, q)
    law = Paths(p, r, q)
    np.testing.assert_allclose(law.z, norm, rtol=1e-11)
    np.testing.assert_allclose(law.share, q @ stat, atol=2e-13)
    expected = [sum(v for s, v in sets.items() if i in s) for i in range(len(p))]
    np.testing.assert_allclose(law.inclusion(), expected, atol=2e-13)
    order = rng.permutation(len(p))
    prefix = law.prefix(order)
    for k in range(len(p) + 1):
        keep = set(order[:k])
        target = sum(v for s, v in sets.items() if s <= keep)
        assert prefix[k] == pytest.approx(target, abs=3e-13)
    flip = Paths(p, r[:, ::-1], q)
    np.testing.assert_allclose(law.share, flip.share, atol=1e-13)
    np.testing.assert_allclose(law.prefix(order), flip.prefix(order), atol=1e-13)


@pytest.mark.parametrize("seed", range(45))
def test_pricing_and_all_dual_certificates(seed):
    rng, p, r, q = draw(seed)
    law = Paths(p, r, q)
    count = len(p)
    c = np.ones(count) if seed % 2 else rng.integers(1, 26, size=count)
    weight = (1, 0, 0.5)[seed % 3]
    powers = np.array(list(product([0, 1], repeat=count)), float)
    utility = np.array([law.prefix(np.flatnonzero(bits), weight)[-1] for bits in powers])
    last = 1e6
    for result in solve(law, c, weight, steps=6, correct=(seed % 3) * 6):
        x, u = result.credit, result.slope
        assert np.all(powers @ x >= utility - 2e-12)
        bound = x @ u / 2
        assert bound <= last + 2e-12
        last = bound
        gap = result.losses[1:] @ (u[result.order] - np.r_[u[result.order[1:]], 0])
        assert gap == pytest.approx(result.gap, abs=2e-12)
        for price in np.r_[-1, 0, u, rng.random(8), 2.0]:
            ids, slack = result.at(price)
            achieved = law.prefix(ids, weight)[-1] - price * c[ids].sum()
            best = np.max(utility - price * (powers @ c))
            assert best >= achieved - 1e-11
            assert achieved + slack >= best - 1e-11
            assert slack <= result.worst + 1e-11
    if not weight:
        assert result.round == 0


def test_repeated_paths_counted_once_for_completion():
    law = Paths([0.25, 0.75], np.zeros((2, 2)), [0, 1])
    np.testing.assert_allclose(law.share, [0.25, 0.75])
    np.testing.assert_allclose(law.inclusion(), [1 - 0.75**2, 1 - 0.25**2])
    np.testing.assert_allclose(law.prefix([0, 1]), [0, 0.25**2, 1])


def test_certificate_refinement_changes_priority():
    p = softmax([1.0, 2.0, 3.0])
    r = np.array([[3, 2, -3], [-1, -1, 2], [-1, 0, -1.0]])
    path = Paths(p, r, [0.1, 0.9])
    states = list(solve(path, steps=15))
    assert states[0].worst > 0.1
    assert states[-1].gap < 1e-11
    assert not np.allclose(states[0].slope, states[-1].slope)


@pytest.mark.parametrize("x", [-1, np.inf, np.nan])
def test_bad_input(x):
    with pytest.raises(ValueError):
        Paths([0.5, x], np.ones((2, 2)), [0.5, 0.5])
    with pytest.raises(ValueError):
        Paths([0.5, 0.5], np.ones((2, 2)), [1, x])
    law = Paths([0.5, 0.5], np.ones((2, 2)), [0.5, 0.5])
    with pytest.raises(ValueError):
        next(solve(law, [x, 1]))
    for ids in ([-1], [1, 1], [2], [1.3], [2**32]):
        with pytest.raises(ValueError):
            law.prefix(ids)


def test_tiny_masses_do_not_produce_spurious_large_gains():
    p = softmax([0, -35, -38])
    r = np.tile(np.linspace(-4, 4, 64), (3, 1))
    law = Paths(p, r, softmax(np.arange(8)))
    np.testing.assert_allclose(law.share, p, atol=1e-13)
    assert np.all(law.inclusion()[1:] < 1e-12)


@pytest.mark.parametrize("seed", range(18))
def test_torch_denominator_numerator_and_gradients(seed):
    torch = pytest.importorskip("torch")
    from src.path_learning import labeled, segment_tables, shares, totals

    rng, p, r, q = draw(seed)
    _, stat, norm, exact = exhaustive(p, r, q)
    law = Paths(p, r, q)
    prob = torch.from_numpy(p[None, :].copy())
    values = torch.from_numpy(r[None, :, :].copy())
    gold = torch.arange(len(q))[None, :]
    u, v = segment_tables(prob, values, gold)
    np.testing.assert_allclose(labeled(v).numpy()[0], exact, rtol=4e-12)
    np.testing.assert_allclose(totals(u, len(q)).numpy()[0], norm, rtol=4e-12)
    credit, z = shares(prob, values, len(q))
    np.testing.assert_allclose(credit[0].numpy(), stat, rtol=3e-12)
    np.testing.assert_allclose(z.numpy()[0], law.z)
    np.testing.assert_allclose(law.share, q @ credit[0].numpy())


def test_autograd_through_hidden_order():
    torch = pytest.importorskip("torch")
    from src.path_learning import direct_loss, loss

    torch.manual_seed(1824)
    start = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    y = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[0, 1, 3], [2, 4, 0]])
    count = torch.tensor([3, 1])

    def f(x, r):
        return loss(x.softmax(1), r, labels, count)

    assert torch.autograd.gradcheck(f, (start, y), fast_mode=True)
    p = start.softmax(1)
    torch.testing.assert_close(
        loss(p, y, labels, count), loss(p, y, torch.tensor([[3, 0, 1], [2, 3, 4]]), count)
    )
    torch.testing.assert_close(
        loss(p, y * 0, labels, count), direct_loss(p, labels, count), atol=1e-7, rtol=1e-6
    )


@pytest.mark.parametrize("kind", ["direct", "pool", "path", "disorder"])
def test_numpy_inference(kind):
    torch = pytest.importorskip("torch")
    from src.passage_paths import potentials
    from src.path_learning import Network

    torch.manual_seed(103)
    f = Network(11, kind)
    w = {k: v.detach().numpy() for k, v in f.state_dict().items()}
    x = torch.randn(3, 10, 11)
    y = torch.randint(-40, 40, (3, 10, 32, 4))
    order = torch.rand(3, 32).argsort(1)
    p, u = f(x, y, order)
    a, b = potentials(
        w, x.numpy(), y.numpy(), np.zeros(11, "f"), np.ones(11, "f"), kind, order.numpy()
    )
    np.testing.assert_allclose(a, p.detach().numpy(), atol=3e-6)
    np.testing.assert_allclose(b, u.detach().numpy(), atol=3e-6)
