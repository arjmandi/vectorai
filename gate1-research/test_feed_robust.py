import pytest
from feed_robust import compare, quantile, sign_check


def test_sign():
    assert sign_check([]) == 1
    assert sign_check([1] * 5) == 0.0625
    assert sign_check([0, 2, 2, -1, -1, 1]) == 1
    assert sign_check([1, 1, 1, -1]) == 0.625
    assert quantile([1, 3], 0.25) == 1.5


def test_crossfit():
    rows = []
    for i in range(5):
        for v in ("original", "anchors", "markers", "both"):
            for name, bits in [("restart_force", 2.0), ("a", 3.0), ("b", 4.0 if i else 0.5)]:
                rows.append(dict(i=i, version=v, method=name, bits=bits))
    report = compare(rows, ["a", "b"])
    assert report["mean"] == 1.0 and report["draws"] == 3125
    assert report["deletions"][0]["winner"] == "a"
    assert report["deletions"][0]["test"] == 1.0
    with pytest.raises(ValueError):
        compare(rows[1:], ["a", "b"])
