from itertools import combinations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

torch = pytest.importorskip("torch")
from src.shortcut import Path, collapse, competitor, envelope, error, square  # noqa: E402


@pytest.mark.parametrize(
    "shift",
    [
        -90.0,
        -20.0,
        -3.0,
        -1.0,
        -0.08,
        -0.07,
        -0.04,
        -0.001,
        -1.0e-6,
        0.0,
        1.0e-8,
        0.003,
        0.075,
        0.09,
        0.13,
        1.0,
        2.0,
        4.0,
        14.0,
        40.0,
        110.0,
    ],
)
def test_integrate(shift):
    def item(t):
        # Change of variables tau = score + T * t, logistic density, direct Bernoulli KL.
        p = expit(-t)
        a = np.logaddexp(0.0, shift - t) - np.logaddexp(0.0, -t) - p * shift
        return float(p * (1.0 - p) * a)

    q = quad(
        item,
        -55.0,
        55.0,
        epsabs=1.0e-13,
        epsrel=2.0e-13,
        points=[0.0, max(-54.0, min(54.0, shift))],
    )[0]
    v = torch.tensor(shift, dtype=torch.float64, requires_grad=True)
    y = square(v)
    assert float(y.detach()) == pytest.approx(q, abs=1.0e-12)
    deriv = torch.autograd.grad(y, v, create_graph=True)[0]
    second = torch.autograd.grad(deriv, v)[0]
    assert second >= -1.0e-13
    assert torch.isfinite(deriv) and torch.isfinite(second)
    if shift == 0:
        assert second == pytest.approx(1 / 6)


@pytest.mark.parametrize("seed", range(50))
def test_spans(seed):
    g = torch.Generator().manual_seed(seed)
    n = 2 + seed % 14
    length = 1 + seed % 5
    x = torch.randn(5, n, 2, generator=g, dtype=torch.double)
    x.requires_grad_(True)
    y = torch.randn(5, n, 2, generator=g, dtype=torch.double)
    valid = torch.rand(5, n - 1, generator=g) > 0.2
    valid[:, 0] = True
    score = envelope(x, valid, length)
    other = []
    for i, r in enumerate(x):
        peak = max(
            r[a, 0] + r[b, 1]
            for a in range(1, n)
            for b in range(a, min(n, a + length))
            if valid[i, a - 1] and valid[i, b - 1]
        )
        other.append(peak - 0.5 * r[0].sum())
    torch.testing.assert_close(score, torch.stack(other))
    result = competitor(x, y, valid)
    assert (result >= -1.0e-12).all()
    result.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert not x.grad[:, 1:][~valid].count_nonzero()
    z = x.detach()
    for kind in ("plain", "boundary", "dynamics", "both"):
        state = {k: torch.randn(5, n, 17, generator=g) for k in (4, 6, 8)}
        assert abs(float(error(z, z, valid, kind, state, state))) < 1.0e-12
    # A compensating shift of span starts and ends leaves every decision unchanged.
    z2 = z.clone()
    z2[:, :, 0] += 4.0
    z2[:, :, 1] -= 4.0
    torch.testing.assert_close(
        competitor(z2, y, valid), result.detach(), rtol=1.0e-11, atol=1.0e-12
    )


@pytest.mark.parametrize("seed", range(26))
def test_edges(seed):
    g = np.random.default_rng(seed)
    cost = {
        (i, j, k): float(g.uniform())
        for i in range(12)
        for j in range(i + 1, min(12, i + 4) + 1)
        for k in range(i, j)
    }
    depth = 4 + seed % 5
    req = (4, 6, 8)
    path, total = collapse(cost, depth)
    assert set(req) <= set(path.ends)
    assert path.mapping()[12] == depth
    best = np.inf
    for cuts in combinations([i for i in range(1, 12) if i not in req], depth - 4):
        stops = sorted([*cuts, *req, 12])
        pieces = list(zip([0, *stops[:-1]], stops, strict=True))
        bill = sum(min(cost.get((a, b, k), np.inf) for k in range(a, b)) for a, b in pieces)
        best = min(best, bill)
    assert total == pytest.approx(best)
    if seed % 7 == 0:
        with pytest.raises(ValueError):
            collapse(cost, 2)
        with pytest.raises(ValueError):
            Path((2, 1), (3, 12))
