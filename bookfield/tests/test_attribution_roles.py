import json

import numpy as np
import pytest

from experiments.attribution_roles import RESULTS, other, summary, validate
from src.field import WEIGHTS, exact_root
from src.memory import encode_level


def rows():
    return json.loads((RESULTS / "swaps.json").read_bytes())


def test_names_do_not_locate_a_sentence():
    checked = validate(rows())
    assert len(checked) == 256
    assert {r["first"] for r in checked} == {0, 1}
    q = "Who received the key from Eve?"
    assert other({"Eve", "Alice"}, q) == "Alice"
    with pytest.raises(ValueError):
        other({"Eve", "Alice", "Bob"}, q)
    counts = {r["method"]: r for r in summary(checked)}
    assert counts["first"]["target"] == "source"
    assert counts["other"]["target"] == "name"
    assert counts["diffusion"]["changed_from_projection"] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [("reference", ""), ("correct", -1), ("diffusion", 2), ("record0", "A"), ("question", "")],
)
def test_bad_row_rejected(key, value):
    a = rows()
    a[-1][key] = value
    with pytest.raises(ValueError):
        validate(a)


def test_two_candidate_order_including_near_ties_and_ties():
    x = np.eye(2, 384, dtype=np.float32)
    model = encode_level(x, np.ones(2), 1)
    assert np.array_equal(model.edges, [[0, 0, 1, 1], [1, 0, 1, 0]])
    gap = np.r_[0, np.logspace(-9, 0, 100), -np.logspace(-9, 0, 100)].astype("f")
    s = np.stack([gap, -gap], axis=1)
    b = model.bias(s)
    for z in (b @ WEIGHTS, exact_root(b)):
        assert np.array_equal(np.sign(z[:, 0] - z[:, 1]), np.sign(gap))
