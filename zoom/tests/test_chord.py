from fractions import Fraction

import numpy as np
import pytest

from src.census_positions import positions
from src.chord import chord, field, omitted

FAMILIES = (
    "equal",
    "peaks",
    "random",
    "rising",
    "perturbed",
    "early",
    "middle",
    "unequal",
    "concave",
)


def choices(scores, seed, minimum=0.2):
    possible = positions(scores, minimum, dense=True)
    by_span = {tuple(a): p for a, p in zip(possible.spans, possible.conditional, strict=True)}
    active = min(4, len(scores) + 1)
    rng = np.random.default_rng(seed)
    priors = [
        *np.eye(4)[:active],
        possible.mixture(),
        *np.pad(rng.dirichlet(np.ones(active), size=5), ((0, 0), (0, 4 - active))),
    ]
    for transfer in (False, True):
        fast = chord(scores, minimum, transfer)
        addr = [tuple(a) for a in fast.spans]
        assert sorted(set(addr), key=lambda p: (p[1] - p[0], p[0])) == addr
        assert {k for k, t in by_span.items() if t.max() >= minimum} <= set(addr)
        assert np.array_equal(fast.conditional, np.asarray([by_span[x] for x in addr]))
        assert fast.work["leaders"] == fast.work["singles"] + fast.work["long_pairs"]
        for prior in priors:
            p, e = possible.probabilities(prior)
            q, f = fast.probabilities(prior)
            assert max(p.max(), e) == pytest.approx(max(q.max(), f), abs=1e-10)
            before = possible.plan(prior)
            after = fast.plan(prior)
            for price in (minimum, (minimum + 1) / 2, 1.0):
                ii = before.choose(price)
                jj = after.choose(price)
                val = p[ii].sum() - len(ii) * price if len(ii) else e - price
                ref = q[jj].sum() - len(jj) * price if len(jj) else f - price
                assert val == pytest.approx(ref, abs=1e-10)


@pytest.mark.parametrize("kind", FAMILIES)
@pytest.mark.parametrize("n", (1, 2, 3, 7, 9, 16, 24, 64))
def test_structures(kind, n):
    choices(field(kind, n), n)
    if n >= 8 and n % 2 == 0:
        ref = {
            "equal": 1,
            "rising": 2,
            "perturbed": 4,
            "early": n + 1,
            "middle": n // 2 + 3,
            "unequal": n + 1,
            "concave": n * (n + 1) // 2,
        }
        if kind in ref:
            assert chord(field(kind, n)).work["leaders"] == ref[kind]


def certify(scores):
    """Check the stated inequalities over the exact rational values of binary64 inputs."""
    flags = omitted(scores)
    for k in (0, 1):
        a, b = (scores if not k else scores[::-1, ::-1]).T
        a, b = list(map(Fraction, a)), list(map(Fraction, b))
        out = flags[k, :: 1 if k == 0 else -1]
        assert out[0] == out[-1] == 0
        for i in np.flatnonzero(out).tolist():
            step = a[i] - a[i + 1]
            assert a[i - 1] - a[i] >= step > 0
            if out[i] == 1:
                assert b[i] - b[i - 1] >= step
            else:
                assert out[i] == 2 and b[i] >= b[i - 1]
                assert max(a[:i]) - a[i] <= Fraction(1, 2) and step * (2 * i + 1) <= 1


@pytest.mark.parametrize("seed", range(140))
def test_local_checks(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed % 25
    if seed % 7 == 0:
        z = rng.integers(-2, 3, (n, 2)).astype(float)
    elif seed % 7 == 1:
        z = field("rising", n)
        z[rng.integers(n), rng.integers(2)] += 2.0**-50
    elif seed % 7 == 2:
        z = rng.normal(size=(n, 2)) * 20
    elif seed % 7 == 3:
        z = field("unequal", n).copy()
        z[rng.integers(n), rng.integers(2)] -= rng.uniform(0.0, 2.0)
    elif seed % 7 == 4:
        z = np.cumsum(rng.uniform(0, 1, (n, 2)), axis=0) * np.array([-1.0, 1.0])
    elif seed % 7 == 5:
        z = field("middle", n)[::-1, ::-1].copy()
    else:
        z = field("early", n)
        z += rng.normal(0, 1e-13, z.shape)
    certify(z)
    choices(z, seed, [0.005, 0.2, 0.4, 0.999, 1.0][seed % 5])


@pytest.mark.parametrize("seed", range(30))
def test_interpolation(seed):
    rng = np.random.default_rng(seed)
    n = 10
    s = rng.uniform(-1, 1, (n, 2))
    if seed % 2:
        s = field("unequal", n)
    flags = omitted(s)
    full = positions(s, dense=True)
    values = {tuple(a): v for a, v in zip(full.spans, full.conditional, strict=True)}
    for side, i in zip(*np.nonzero(flags), strict=True):
        t = s[:, side]
        delta = 1 if side == 0 else -1
        x = t[i] - t[i + delta]
        y = t[i - delta] - t[i]
        lam = -np.expm1(-x) / (np.expm1(y) - np.expm1(-x))
        for j in range(i + delta, n if side == 0 else -1, delta):

            def get(k, side=side, j=j):
                return values[k, j + 1] if side == 0 else values[j, k + 1]

            assert np.all(get(i) <= lam * get(i - delta) + (1 - lam) * get(i + delta) + 1e-12)


def test_errors():
    for s in (np.zeros((0, 2)), np.zeros((3, 1)), np.array([[np.inf, 0]])):
        with pytest.raises(ValueError):
            chord(s)
        with pytest.raises(ValueError):
            omitted(s)
    with pytest.raises(ValueError):
        chord(np.ones((3, 2)), 0.0)
    with pytest.raises(ValueError):
        field("concave", 0)
