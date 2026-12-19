from types import SimpleNamespace

import numpy as np
import pytest

from src.peony import Graph
from src.poppy_evaluation import CHANGE, OUTPUT, evaluate, losses


def test_removing_an_earlier_answer_is_charged_at_the_right_expansion():
    e = ((1, 2),)
    f = ((2, 3),)
    combined = ((1, 3),)
    g = Graph.make([(e, e, combined), (e, f, f)])
    missing = losses([SimpleNamespace(graph=g)], g.index[None])
    assert missing.tolist() == [[[0, 0], [1, 0]]]
    y = np.zeros((1, 2, 3, len(OUTPUT) + 1))
    y[0, 0, :, 0] = [0.8, 0.4, 0.7]
    y[0, 1, :, 0] = [0.9, 0.2, 0.1]
    y[0, 0, :, 1] = [0.0, 1.0, 1.0]
    y[0, 1, :, 1] = [1.0, 0.0, 0.0]
    y[0, 0, :, 3] = [0.0, 1.0, 1.0]
    v, r = evaluate(y, OUTPUT + ("answer",), missing, np.array([True, False]))
    assert np.array_equal(v[..., 0], y[0, :, :, 0])
    assert r[:, CHANGE.index("drop")].tolist() == [1, 1]
    assert r[:, CHANGE.index("twice")].tolist() == [0, 1]
    assert r[:, CHANGE.index("new_drop")].tolist() == [1, 0]
    assert r[:, CHANGE.index("lost_hit")].tolist() == [0, 1]
    with pytest.raises(ValueError):
        evaluate(y, OUTPUT + ("answer",), missing, np.ones(2, bool))
