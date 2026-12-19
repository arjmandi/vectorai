import numpy as np

from experiments.crest_limits import collect, depths, hypothetical


def test_no_matching_forecast():
    a = np.zeros((5, 8), bool)
    a[1, 3] = True
    a[1, 6] = True
    b = a.copy()
    b[4, 0] = True
    h = np.array([1, 0, 0, 0, 1], bool)
    d, p = hypothetical(a, b, h)
    assert d.tolist() == [36, 24, 36, 36, 36]
    assert p.tolist() == [36, 24, 37, 37, 12]
    result = collect([([("raw", d, p)], [1, 2, 3, 7, 9], {}, h)])
    _, teacher, prices, count = result
    assert teacher["raw"][0][1] == (24, 48)
    assert prices["raw"] == [(24, True), (24, False), (None, False), (None, False), (0, True)]
    rows = list(depths(count, 5))
    assert rows[-1] == dict(method="raw", target="human", depth=0, n=2, by_now=3)
