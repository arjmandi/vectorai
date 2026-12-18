import numpy as np

from src.mango_replay import DESIGN, PRIMARY_ID, REFERENCE, Tape, plan, quoted
from src.mango_stats import envelope
from src.mango_work import body


def test_paid_addresses_and_ties():
    rng = np.random.default_rng(42)
    n = 8
    zeros = np.zeros((n, 8))
    d = dict(
        ids=zeros,
        prior=zeros,
        locator=np.zeros((n, 8, 6)),
        scores=rng.normal(size=(3, n, 8)),
        choices=rng.uniform(size=(3, n, 8, 10, 8)),
    )
    w = body(d)
    expensive = np.zeros((11, n, 8, 7))
    expensive[:, :, :, 1] = 1
    expensive[:, :, :, 2] = np.arange(8)[None, None, :] % 2
    cost = np.ones((11, n, 8, 2), "i")
    cheap = np.ones((3, n, 8, 10, 2), "i")
    cheap[..., 1] = 2
    t = Tape.make(d, w, cheap, expensive, cost)
    for i in [*range(0, len(DESIGN), 97), PRIMARY_ID, REFERENCE]:
        t.verify(i, d, w, cheap, expensive, cost, False)
        t.verify(i, d, w, cheap, expensive, cost, True)
        z, k = plan(i, w)
        assert k.sum() == DESIGN[i][5] and (t.bill[z, np.arange(n), 0] == k).all()
    assert (t.ranks[REFERENCE] == 1).all()
    assert quoted(["  test  "], 0, 0, 8) == (2, 6)


def test_same_cost_mixture_is_stronger_than_a_fixed_choice():
    a, b, c = envelope(np.array([[0.7, 0.74, 0.85], [0.82, 0.81, 0.76]]), np.array([0.5, 1.5]))
    assert np.allclose(a, [0.7, 0.82])
    assert np.allclose(b, [0.7375, 0.785])
    assert np.allclose(c, [0.7375, 0.82])
