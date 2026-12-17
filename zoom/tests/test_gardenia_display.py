import numpy as np

from src.azalea_scope import Guard
from src.gardenia_display import Detail, expose, legal, policy_names
from src.guten_windows import QUANTUM


def test_allocation_preserves_cell_events_even_for_signed_inputs():
    v = np.array([[0, 1], [1, 2], [0, 2], [2, 3]])
    e = np.arange(0, 21, 5)
    y = np.array([[1, 4], [2, 7], [1, 10], [14, 20]])
    p = np.array([0.25, 0.25, 0.25, 0.25])
    d = Detail.make(v, e, y, p)
    assert list(d.index) == [0, 2, 2, 4]
    w = np.array([0.4, 0.1, -0.2, 0.3])
    raw, f = d.allocate(w, "detail")
    assert f[-1] == 0.25 * p[-1]
    for a, b in e[v]:

        def pay(x, y, a=a, b=b):
            return y[(a <= x[:, 0]) & (x[:, 1] <= b)].sum()

        assert np.isclose(pay(raw, f), 0.75 * pay(e[v], w) + 0.25 * pay(y, p))


def test_guard_and_negative_term():
    g = Guard.make("Not a thing. Then try again.".split())
    x = np.array([[0, 1], [2, 3], [3, 4], [0, 4]])
    w = np.array([2, 4, 8, -9])
    z, m = legal(g, x, w, "guard")
    assert z.tolist() == [[0, 3], [0, 4], [3, 4]] and m.tolist() == [6, -9, 8]
    offers, proof = expose(g, x, w / QUANTUM, "guard")
    assert proof[5] == 24 and proof[7] == proof[8] == 24
    assert offers["coupled"][0] == [((3, 4),)] * 3


def test_menu():
    assert len(policy_names()) == 225 and len(policy_names("full_joint_detail__coupled")) == 227
