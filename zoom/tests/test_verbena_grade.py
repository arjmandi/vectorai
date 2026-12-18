import numpy as np

from src.freesia_book import LEGACY, PRIMARY
from src.poppy_decision import book, labels
from src.verbena_grade import FOCUS, OTHER, aggregate


def test_rational_and_floating_votes_remain_separate():
    config = book([PRIMARY, LEGACY] + ["earlier_" + str(i) for i in range(218)])
    assert all(t in labels(config) for t in OTHER)

    class Tiny:
        start = np.array([[0, 1, 2]])
        sizes = np.ones((1, 3), "i")

        def links(self):
            yield np.ones((1, 1), bool), np.ones((1, 1), bool)

    y = np.zeros((3, 12))
    y[:, 0] = [0.1, 0.3, 0.2]
    choices = np.zeros((1, 2, 3, 3), "i")
    old = np.zeros((1, len(config), 3), "i")
    quality, steps, changes = aggregate(
        Tiny(), y, choices, (config, old), np.array([[True, False, True, True, False]])
    )
    assert quality.shape == (5, len(FOCUS), 3, 11)
    assert np.allclose(quality[0, :, 1, 0], 0.3) and not quality[1].any()
    assert steps[0, 0, 0] == 1 and not changes.any()


def test_reselect_on_book_axis_even_when_alternatives_outnumber_books(monkeypatch):
    from src import verbena_grade as vg
    from src.poppy_evaluation import OUTPUT

    config = book([PRIMARY, LEGACY] + ["earlier_" + str(i) for i in range(218)])
    monkeypatch.setattr(vg, "weights", lambda n: np.ones((4, 60)))
    rivals = np.zeros((60, len(config), 3, len(OUTPUT)))
    quality = np.zeros((60, len(vg.CONDITIONS), len(FOCUS), 3, len(OUTPUT)))
    rivals[:, 7, 0, 0] = 1
    rows = vg.compare(quality, rivals, config)
    row = next(
        x for x in rows if x["metric"] == "f1" and x["against"] == "all" and x["level"] == "48"
    )
    assert row["delta"] == -100 * 60 / 1800
