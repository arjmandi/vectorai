import numpy as np

from src.sumac_grade import METRICS, anonymous, controls, covers, measure
from src.sumac_pairs import PRIMARY, SIZES, inventory


def test_address_ceiling_full_search():
    rng = np.random.default_rng(202)
    for n in (1, 4, 17, 35, 44):
        u = np.sort(rng.integers(0, 20, n))
        v = u + rng.integers(1, 5, n)
        row = np.column_stack([u, v])
        for width in (1, 3, 30):
            hits = {(u[i], v[j]) for i in range(n) for j in range(i, min(i + width, n))}
            for a in range(22):
                for b in range(a + 1, 25):
                    assert covers(row, [(-1, -1), (a, b)], width) == ((a, b) in hits)


def test_wrong_source_can_still_get_words_but_never_location():
    scores = np.array([[[0, 1, 1], [0, 2, 2], [0, 3, 7], [0, 4, 0]]], float)
    refs = [(0, 0, 0), (1, 1, 0), (1, 1, 1), (0, 0, 0)]

    def mark(i, a, b):
        assert a == 0 and b == i + 1
        return refs[i]

    r = measure(scores, np.array([9, 8, 1, 0]), mark, np.array([0, 1]))
    assert r.shape == (2, 1, len(METRICS))
    np.testing.assert_array_equal(r[0, 0], [0, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(r[1, 0], [1] * 10)
    np.testing.assert_array_equal(anonymous([8, 8], r)[0], [2, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1])


def test_primary_faces_all_other_affordable_variants():
    for name in SIZES:
        arms = set(inventory(name))
        c = controls(name)
        assert arms - set(c["compact"]) - set(c.get("paid", [])) == {PRIMARY}
        assert set(c["direct_menu"]) <= set(c["compact"])
        assert set(c["primary_controls"]) <= set(c["direct_menu"])
        assert all(not x.startswith("solve") for x in c["direct_menu"])
