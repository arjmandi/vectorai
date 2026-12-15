import numpy as np
import pytest

from experiments import plural_grade as grade
from experiments.plural_fit import outcomes
from src.absence import Example
from src.plural import LEVELS, Choices


def fixture():
    x = Example("director", "XXX?", "film", "Abe and Mia", ("Abe", "Mia"))
    y = Example("director", "XXX?", "movie", "Abe and Mia", ("Mia",))
    q = Choices(
        np.arange(2),
        np.array([0, 2, 4]),
        np.full((2, len(LEVELS)), [[0], [2]]),
        (((0, 3),), ((0, 3), (8, 11)), ((8, 11),), ((0, 3), (8, 11))),
        None,
        None,
    )
    return [x, y], q


def test_oracles():
    data, q = fixture()
    assert outcomes(q, data).tolist() == [[0, 1], [1, 1], [1, 0], [0, 0]]
    assert grade.oracles(data, q)["count"].tolist() == [1, 2]
    assert grade.oracles(data, q)["reachable"].tolist() == [1, 2]


def test_weights(monkeypatch):
    _, q = fixture()
    single = np.asarray([0.8, 0.0, 0.9, 0.05])
    multiple = np.asarray([0, 0.25, 0.01, 0.03])
    scores = dict(alone=single, multiple=multiple, full=single, short=single, numeric=single)
    monkeypatch.setattr(grade, "predictions", lambda *_: scores)
    chosen = grade.propose(1, q, {"selected": 0})
    assert chosen["utility_2"].tolist() == [0, 2]
    assert chosen["utility_4"].tolist() == [1, 2]
    assert chosen["utility_8"].tolist() == [1, 2]


def test_aggregation():
    data = np.asarray([[[[5, 9, 10, 1, 1]], [[2, 2, 2, 1, 2]]]], float)
    assert grade.rates(data)["multi"][0, 0] == pytest.approx(2 / 3)
    assert grade.rates(data)["f1"][0, 0] == pytest.approx((10 / 19 + 1) / 2)
    with pytest.raises(ValueError):
        grade.rates(np.zeros_like(data))
