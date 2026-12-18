import numpy as np
import pytest

from src.cashew import Parameters, bill


def test_serving_manifest_cannot_carry_answers_or_arbitrary_keys():
    data = dict(
        center=np.zeros(80),
        scale=np.ones(80),
        beta=np.zeros(81),
        true=np.arange(2980, dtype=float),
        false=np.arange(21596, dtype=float),
    )
    a = Parameters.make(data)
    assert a.fit.apply(np.ones((3, 80))).tolist() == [0.5, 0.5, 0.5]
    for v in (
        dict(data, answers=np.zeros(2048)),
        dict(data, true=data["true"][::-1]),
        dict(data, beta=np.ones(80)),
        dict(data, scale=np.zeros(80)),
    ):
        with pytest.raises(ValueError):
            Parameters.make(v)
    assert bill(500, 3) == 503 * 768
