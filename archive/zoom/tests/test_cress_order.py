import numpy as np

from src.cress_access import Archive, Request
from src.cress_order import OBJECTIVES, ORDERS, Context, batch, walk


def example():
    rng = np.random.default_rng(77)
    groups = np.array([3, 5, 0, 1, 2, 4, 0, 1, 6])
    edges = (np.eye(3, dtype=bool), np.ones((3, 3), bool))
    inputs = rng.integers(10, 55, 7)
    a = rng.random((3, 9, 6))
    k = a @ a.swapaxes(1, 2)
    req = Request(
        edges,
        np.array([[0, 0, 1], [1, 1, 2], [2, 2, 0], [1, 0, 0]]),
        groups,
        inputs,
        k,
        rng.random((9, 2)),
    )
    archive = Archive(groups, rng.random((9, 2)), np.ones((9, 4)))
    return Context.make(req, 418), archive


def test_access_prefix_does_not_depend_on_an_unobserved_reply():
    c, a = example()
    for k in ORDERS:
        first = walk(c, "medium", k, a.account().buy)
        for t in (0, 1, 2, 5):
            z = np.isin(a.groups, first.sequence[:t])
            b = Archive(a.groups, np.where(z[:, None], a.post, 1 - a.post), a.measurements)
            acc = b.account()
            end = walk(c, "medium", k, acc.buy, limit=t + 1)
            assert np.array_equal(acc.order, first.sequence[: t + 1])
            assert np.array_equal(end.paths[: t + 1], first.paths[: t + 1])
            np.testing.assert_array_equal(end.gains, first.gains[: t + 1])


def test_simultaneous_replay_and_prices():
    c, a = example()
    paths, seq, gains, meters, (checked, changed, gap) = batch(c, a, True)
    assert checked == len(ORDERS) * len(OBJECTIVES) and changed == 0 and gap < 1.0e-11
    assert (meters[..., 2] == c.q.inputs.sum()).all()
    assert (meters[..., 3] == 7).all()
    assert (seq.shape[-1], paths.shape[-2]) == (7, 8)
    assert np.array_equal(
        paths[:, :, -1], np.broadcast_to(paths[:, 0:1, -1], paths[:, :, -1].shape)
    )
    assert np.all(gains[:, 0] >= 0)
