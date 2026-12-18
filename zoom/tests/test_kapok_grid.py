import numpy as np

from src.kapok_grid import SCALE, STEPS, masks, package, place, report


def test_duplicate_placement():
    a = masks([1, -3, 1], [3, -1, 3])
    assert np.all(a[STEPS.index(4)] == [0, SCALE / 2])
    assert np.all(a[STEPS.index(8)] == [0, SCALE / 2])
    assert np.all(a[STEPS.index(2)] == SCALE)
    assert np.all(masks([-1, 0], [1, 1])[:, 0] == SCALE)
    assert np.all(masks([1022], [1025])[-1] == [SCALE, 3])


def test_exhaustive_offsets():
    rng = np.random.default_rng(591)
    for n in range(9):
        outer = np.sort(rng.integers(0, 2000, (n, 2)), axis=1) + [0, 1]
        outer[:, 1] = outer[:, 0] + rng.integers(1, 270, n)
        place(outer, outer[:, 1] - outer[:, 0], True)


def test_reports():
    rows = [
        ("a", True, True, *place(np.array([[1023, 1071]]), np.array([1]), True)),
        ("a", False, False, *place(np.array([[100, 300]]), np.array([2]), True)),
        ("b", True, False, *place(np.zeros((0, 2), "i"), np.zeros(0), True)),
    ]
    d = package(rows, ("all", "seen", "new"))
    t = list(report("all", d["all"], 128))
    assert len(t) == 2 * 3 * (2 * len(STEPS) + 1)
    assert t[0]["gap"] == 1 and t[0]["unit"] == 1 and t[0]["count"] == 2
    assert t[-6]["gap"] == 1 and t[-3]["gap"] == 1 - 1 / SCALE
    assert all(r["n"] == 3 and r["groups"] == 2 for r in t)
