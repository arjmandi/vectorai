import numpy as np
import pytest
from scipy.linalg import expm

from src.tamarind_search import (
    MENU,
    NAMES,
    Field,
    best,
    center,
    heads,
    label_term,
    moments,
    normalize_scores,
    predict,
    teacher_term,
    train,
)


def toy(p=5):
    r = np.random.default_rng(1284)
    x, z, u, v = [r.normal(size=(k, p)) for k in (22, 9, 22, 9)]
    y = r.integers(len(z), size=len(x))
    return x, z, center(u)[1], center(v)[1], y


def test_materialized_teacher_and_human_and_scale():
    x, z, u, v, y = toy()
    n, m = len(x), len(z)
    t = u @ v.T
    h = m * np.eye(m)[y] - 1
    assert np.allclose(x.T @ t @ z / n / m, teacher_term(x, z, u, v))
    assert np.allclose(x.T @ h @ z / n / m, label_term(x, z, y))
    a, b, signals, r = moments(x, z, u, v, y)
    truth = (r["teacher"] * t + r["human"] * h) / 2
    assert np.allclose(signals["both"], x.T @ truth @ z / n / m)
    for k in ("human", "teacher"):
        assert np.isclose(np.linalg.norm(signals[k]), np.linalg.norm(a @ b))
    with pytest.raises(ValueError):
        label_term(x, z, -y - 1)


@pytest.mark.parametrize("degenerate", [False, True])
def test_solution_against_unrelated_augmented_exponential(degenerate):
    x, z, u, v, y = toy(4)
    if degenerate:
        x[:, 2] = x[:, 1]
        z[:, 1] = z[:, 0]
    a, b, targets, r = moments(x, z, u, v, y)
    f = Field.from_moments(a, b)
    c = targets["both"]
    h = np.kron(a, b) + f.ridge * np.eye(16)
    unit = np.eye(4)
    aug = np.zeros((17, 17))
    aug[:16, :16] = -h
    aug[:16, 16] = c.ravel()
    for t in (0, 1e-8, 0.2, 2, 20, 100):
        direct = expm(aug * t) @ np.r_[unit.ravel(), 1.0]
        assert np.allclose(direct[:-1], f.solve(c, t).ravel(), rtol=1e-10, atol=1e-10)
    assert np.allclose(np.linalg.solve(h, c.ravel()), f.solve(c, np.inf).ravel())
    t = 0.4
    dt = 1e-5
    w = f.solve(c, t)
    rhs = c - a @ w @ b - f.ridge * w
    assert np.allclose(rhs, (f.solve(c, t + dt) - f.solve(c, t - dt)) / (2 * dt), atol=1e-8)

    def energy(w):
        s = (r["teacher"] * (u @ v.T) + r["human"] * (len(z) * np.eye(len(z))[y] - 1)) / 2
        return np.mean((x @ w @ z.T - s) ** 2) / 2 + f.ridge * (w * w).sum() / 2

    step = np.arange(16).reshape(4, 4) / 11
    assert np.allclose(
        -np.sum(rhs * step), (energy(w + dt * step) - energy(w - dt * step)) / (2 * dt), atol=1e-8
    )
    with pytest.raises(ValueError):
        f.solve(c, -0.1)


def test_all_heads_are_independent_of_question_neighbors():
    x, z, u, v, y = toy(6)
    w, checks = train(x, z, u, v, y)
    assert max(r["relative"] for r in checks) < 1e-11
    a = list(predict(w, x, z))
    b = list(predict(w, x[2:4], z))
    assert [r[0] for r in a] == list(heads())
    for (name, q, d), (other, qsmall, dsmall) in zip(a, b, strict=True):
        assert name == other
        assert np.allclose(q[2:4] @ d.T, qsmall @ dsmall.T)
    assert len(set(NAMES)) == len(MENU) == 636
    assert sum(p.early for p in MENU) == 360


def test_all_ties_at_cutoff_and_constant_word_ranks():
    r = np.random.default_rng(222)
    for s in [r.integers(-2, 3, (29, 50)).astype(float), np.ones((29, 50)), r.random((29, 50))]:
        for k in (1, 7, 24, 49):
            assert np.array_equal(best(s, k), np.argsort(-s, axis=1, kind="stable")[:, :k])
    assert not normalize_scores(np.ones((8, 11))).any()
    with pytest.raises(ValueError):
        best(np.full((5, 30), np.nan))
