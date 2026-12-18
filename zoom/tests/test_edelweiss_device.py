import numpy as np

from src.edelweiss_device import canonical, challenge, compare
from src.edelweiss_pad import Schedule
from src.myrtle_data import Panel


def panel(seed):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(3, 66, size=239)
    ids = rng.integers(4, 1000, size=sizes.sum())
    return Panel(ids, np.cumsum([0, *sizes]), np.arange(len(sizes)))


def test_each_shape_has_two_schedules():
    s = Schedule.reconstruct(panel(14), panel(71))
    x = s.panel
    z = np.stack((np.add.reduceat(x.ids, x.ptr[:-1]), s.width, s.batch), axis=-1).astype("f")

    def run(ids, mask):
        height, width = ids.shape
        assert height == 16 and (mask.sum(-1) > width - 8).all()
        return np.stack((ids.sum(-1), np.full(height, width), np.full(height, height)), axis=-1)

    a, first = canonical(s, z, run)
    b, last = challenge(s, run)
    assert a.tobytes() == b.tobytes()
    assert first != last
    assert np.array_equal(a[:, 1], s.minimum) and (a[:, 2] == 16).all()
    assert compare(z, a)["changed"] == s.redo.sum()


def test_arbitrary_order_with_exact_ties():
    x = np.array([[3, 2, 1], [1, 1, 1]], "f")
    r = compare(x, x[:, ::-1])
    assert r == dict(n=2, changed=1, different=1, max_logit=2, max_flipped_margin=1)
