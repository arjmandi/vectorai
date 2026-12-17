import numpy as np

from experiments.birch_live_report import price


def test_overcomes_mixture():
    names = ["variant.next", "a.fixed1", "b.fixed2", "c.fixed3"]
    a = np.tile([2750, 2590, 2737, 2720], (20, 1))
    w = np.tile([1.0, 0.75, 3.0, 4.0], (20, 1))
    old = np.full(20, 2736)
    mask = np.array([False, True, True, True])
    v = price(names, a, w, mask, old, old)
    assert v["limits"][0]["reliable"] == v["limits"][1]["reliable"] == 1
    assert v["limits"][0]["minimum"] == 0.75 + (2682 - 2590) / (2737 - 2590) * (3.0 - 0.75)
    assert v["mixtures"][0]["ratio"] is None
    a[6, 1:] = 0
    v = price(names, a, w, mask, old, old)
    assert v["limits"][0]["reliable"] == 0 and v["limits"][0]["ratio_n"] == 18


def test_price_unavailable():
    names = ["variant.next", "a.fixed1", "b.fixed2"]
    a = np.tile([2750, 2590, 2600], (20, 1))
    w = np.tile([1.0, 2.0, 3.0], (20, 1))
    old = np.full(20, 2736)
    mask = np.array([False, True, True])
    v = price(names, a, w, mask, old, old)
    assert v["limits"][0]["reliable"] == 0
    assert v["limits"][0]["control"] is None
    assert v["mixtures"][0]["gain"] is None
    assert v["limits"][0]["ratio_n"] == 0
