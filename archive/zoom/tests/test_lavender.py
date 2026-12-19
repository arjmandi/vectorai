import numpy as np

from src.lavender import centered, histories


def test_reading_does_not_consult_another_request_or_a_future_width():
    g = np.random.default_rng(9864)
    z = centered(g.normal(size=(6, 4, 5, 3)))
    w = np.array(
        [
            [0, 40, 47, 150],
            [0, 0, 45, 66],
            [0, 0, 0, 0],
            [0, 41, 41, 41],
            [0, 34, 72, 190],
            [0, 9, 10, 12],
        ]
    )
    v = histories(z, w)
    assert v.shape == (6, 4, 20, 3)
    for k in range(4):
        t = z.copy()
        t[1:] = g.normal(size=t[1:].shape)
        t[0, k + 1 :] = g.normal(size=t[0, k + 1 :].shape)
        np.testing.assert_array_equal(histories(t, w)[0, : k + 1], v[0, : k + 1])
        np.testing.assert_array_equal(histories(z[:, : k + 1], w[:, : k + 1]), v[:, : k + 1])
    np.testing.assert_array_equal(v[1, 0], v[1, 1])
    np.testing.assert_array_equal(v[2, 0], v[2, 3])
    np.testing.assert_array_equal(v[3, 1], v[3, 3])
    np.testing.assert_array_equal(v[1, -1, 10:15], z[1, 2])
    np.testing.assert_array_equal(v[3, -1, 15:20], z[3, 0])


def test_common_offsets_do_not_change_margins():
    x = np.arange(48, dtype="d").reshape(4, 4, 3)
    np.testing.assert_allclose(centered(x), centered(x + x[:, :, :1]))
