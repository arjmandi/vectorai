import numpy as np

from src.zinnia_report import NAMES, UNITS, summary


def test_reselection_is_paired():
    books = [17, 32]
    names = ["adaptive_" + k for k in UNITS] + ["single_a", "single_b"]
    a = np.full((2, 5, 3), 100.0)
    a[:, :, 0] = 2
    a[0, 3, 1] = 60
    a[1, 4, 1] = 60
    a[:, :, 2] = a[:, :, 0] * 64 + a[:, :, 1]
    rows = [
        dict(
            book=i,
            method="k",
            policy=k,
            n=30,
            peak=10,
            calls=2,
            words=80 if k == "full_words" else 100,
            blend=208 if k == "full_words" else 228,
        )
        for k in NAMES
        for i in books
    ]
    t, p = summary(books, "k", rows, names, a, np.ones((2, 3)), draws=1000)
    assert len(t) == 18 and len(p) == 27
    (r,) = [v for v in p if v["against"] == "previous" and v["unit"] == "words"]
    assert r["delta"] == 0 and r["lo"] < 0 and r["hi"] == 0
