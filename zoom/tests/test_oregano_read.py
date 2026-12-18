import numpy as np
import pytest

from src.caraway_reader import MISSING, Sample
from src.oregano_read import collect, outer, restored


class Model:
    def predict(self, ids, types, visible):
        return np.arange(ids.size * 11, dtype="f").reshape(*ids.shape, 11)


def test_save_roles_at_piece_edges_and_zero_piece_words():
    sizes = np.array([2, 0, 1, 1])
    s = Sample(0, 6, 10, [101, 102, 7, 9, 10, 11, 102], 2, sizes, 1)
    data = np.array([[6, 10, 7, 2, 1, 7], [0, 0, 0, 0, 1, 0]])
    base = dict(
        sizes=sizes,
        data=data,
        ptr=np.array([0, 4, 4]),
        score=np.zeros((4, 2), "f"),
        null=np.zeros((2, 2), "f"),
    )
    values = collect(Model(), base, [s])
    assert values["score"].tolist() == [
        [22, 34, 24, 36],
        [MISSING] * 4,
        [44, 45, 46, 47],
        [55, 56, 57, 58],
    ]
    y = restored(base, values)
    assert y["null"].tolist() == [list(range(11)), [0] * 11]
    assert outer(base, y)["score"].shape == (4, 2)
    with pytest.raises(ValueError):
        collect(Model(), base, [s, s])
    with pytest.raises(ValueError):
        collect(Model(), base, [])
    values["score"][1, 2] = 0
    with pytest.raises(ValueError):
        restored(base, values)
