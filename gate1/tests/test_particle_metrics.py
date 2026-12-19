import numpy as np
from particles import Shape, encode, solve
from particles_audit import audit, continuous
from particles_score import CANDIDATE, contrast


def test_reduced_reference():
    s = Shape("evolving", 6, 6, 4, 10, 75)
    rng = np.random.default_rng(2026)
    w = {k: rng.normal(size=dim) * 0.2 for k, dim in s.shapes.items()}
    wire = encode(s, w, 500)
    literal = solve(wire, reference=True)[0]
    np.testing.assert_allclose(continuous(wire, block=8), literal, rtol=2e-6, atol=2e-9)
    _, values = audit(wire, solve(wire)[0])
    assert values["value_cross_norm"] > 0
    assert 0 < values["tv_content"] < 1 and 0 < values["tv_time"] < 1
    assert values["binary64_max_abs"] == 0


def test_comparison():
    data = {
        CANDIDATE: np.array([0.6, 0.6, 0.6]),
        "a": np.array([0.4, 0.8, 0.0]),
        "b": np.array([0.4, 0.0, 0.8]),
    }
    for high in (True, False):
        item = contrast(
            "test", 100, "score", data, {"refit": ["a", "b"]}, higher=high, principal=True
        )[0]
        assert item["pass"] == 0 and item["upper"] < 0
        assert item["selected_draws"] == 1
