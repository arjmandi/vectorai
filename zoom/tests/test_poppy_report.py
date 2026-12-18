import numpy as np

from src.freesia_book import LEGACY, PRIMARY
from src.poppy_decision import book, choose
from src.poppy_report import comparisons, maximum


def test_strongest_whole_policy_differs_from_width_envelope():
    rng = np.random.default_rng(9072)
    a = rng.random((40, 301, 3))
    ids = tuple(range(0, len(a), 2))
    t = maximum(a, ids, step=3)
    sample = a[list(ids)]
    assert np.array_equal(t[:, :3], sample.max(0))
    assert np.allclose(t[:, 4], sample.mean(2).max(0))
    assert np.mean(t[:, 3] - t[:, 4]) > 0


def test_held_out_choice_can_be_a_previous_policy():
    older = [
        PRIMARY,
        LEGACY,
        PRIMARY.split("__")[0] + "__independent",
        LEGACY.split("__")[0] + "__independent",
    ]
    older += [str(j) + "__forward" for j in range(216)]
    c = book(older)
    y = np.zeros((len(c), 3, 2))
    y[552] = 2
    selected = choose(c, y)
    rows = list(comparisons(c, selected))
    assert rows and all(k not in ids for _, _, k, _, ids in rows)
    assert sum(t == "direct" and len(ids) == 472 for *_, t, ids in rows) == 3
    assert sum(t == "any_other" and len(ids) == 771 for *_, t, ids in rows) == 3
