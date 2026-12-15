import numpy as np
import pytest

pytest.importorskip("orjson")
pytest.importorskip("torch")
from experiments.tangent_grade import grade_questions, panels  # noqa: E402
from src.tangent_data import STRENGTH  # noqa: E402


def test_comparison_units_and_retrieval_split():
    owner = np.array(["alice", "alice", "oz", "oz"])
    x = np.arange(4 * 4 * 7).reshape(4, 4, 7)
    table = panels(x, owner)
    np.testing.assert_array_equal(table["absolute"], x[:, 0] + x[:, 1])
    np.testing.assert_array_equal(table["paired"], x[:, 2])
    np.testing.assert_array_equal(table["own"], np.vstack((x[:2, 0], x[2:, 1])))
    names = ["direct128", "field128", "none"]
    n = len(STRENGTH)
    sums = np.ones((n, 3, len(x), 4, 7))
    sums[:, 1, :, :, 1] = 0.25
    sums[:, 1, :, 2, 1] = 4
    rows, pairs = grade_questions(names, sums, owner)
    assert len(rows) == len(names) * n * len(table)
    assert len(pairs) == 4
    for p in pairs:
        assert p["strength"] in (1, 2) and p["questions"] == 4
        assert p["delta"] == (-0.5 if p["view"] == "absolute" else 1.0)
        assert p["lower"] == p["upper"] == p["delta"]
