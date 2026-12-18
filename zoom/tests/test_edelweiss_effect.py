import numpy as np

from experiments.edelweiss_effect import measure
from src.lilac import ANSWERS


def test_a_fixed_prediction_can_have_a_different_certificate():
    raw = [
        dict(PassageID="1", QuestionID="Q", PassageEditID=i * 2, sentence2="Q", label=ANSWERS[i])
        for i in range(2)
    ]
    x = np.zeros((2, 4, 3))
    x[:, :, 0] = 2
    z = x.copy()
    z[1, 1:, 0] = 1
    y = z.copy()
    y[1, 1:, 1] = 2
    a = measure(raw, x, z)
    assert a.shape == (1, 2, 5, 8)
    assert (a[0, 0] == a[0, 1]).all()
    assert a[0, 0, 4].tolist() == [1, 0, 0, 0, 0, 1, 1, 0]
    assert measure(raw, z, y)[0, 1, 4].tolist() == [1, 0, 1, 1, 1, 1, 0, 1]
