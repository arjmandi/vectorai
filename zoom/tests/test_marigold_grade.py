from collections import Counter

import numpy as np

from src.dill import Source
from src.guten import Shelf
from src.marigold_grade import coverage, flagged, measure


def test_missing_word_or_fourth_copy_stays_in_denominator():
    s = Shelf.build(["No snow fell. Although x x x x y."])
    f = Source.make(s, lambda t: t.lower().replace(".", "").split())
    p = flagged(s, f.guard)
    y = measure(f, p, {"y"}, list("xxxxy"), [], Counter("xxxxx"), 4, 9)
    assert y[-2] == 0.6 and y[-1] == 0.75 and y[0] == y[1] == 1 and y[6] == 1
    z = coverage(Counter("xxxxx"), {"y"}, list("xxxxy"))
    np.testing.assert_array_equal(z, [5, 4, 3, 3, 0.6, 0.75, 1, 1, 0, 0, 0])


def test_prior_comparison_keeps_book_before_policy():
    ids = np.r_[0:220, 435:441]
    scores = np.broadcast_to(np.arange(60)[:, None, None, None], (60, 451, 3, 3))
    hit = scores[:, :, :, 2][:, ids]
    assert hit.shape == (60, 226, 3) and np.all(hit[27] == 27)
