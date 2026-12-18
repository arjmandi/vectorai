import numpy as np

from src.azalea_scope import Guard
from src.caraway_scope import Scope, boundaries


def test_sentences_guards_and_empty():
    for text in [
        "A story . She hasn ’ t heard . They went .",
        "John can ' t hear . He knows .",
        "Something . Denial of entry . Nothing here .",
        "Mr. Fred. Yes, he said. “No!” Father looked back.",
        "Nobody noticed … They won't stop .",
    ]:
        w = text.split()
        b = boundaries(w, np.arange(len(w)))
        s = Scope.make(b, "cue")
        g = Guard.make(w)
        assert np.array_equal(s.bounds, g.bounds)
        assert np.array_equal(s.cue, g.cue)
        assert np.array_equal(s.left, g.left) and np.array_equal(s.right, g.right)
        a = Scope.make(b)
        for k in range(len(w)):
            i, j = a.close(k, k + 1)
            assert a.inspect([(i, j)])["broken"] == 0 and i <= k < j
            assert a.close(k, k + 1, True) == g.close(k, k + 1, True)
    assert Scope.make(boundaries([], [])).valid.tolist() == [True]


def test_wide_and_split():
    w = "John didn ' t speak . They smiled .".split()
    b = boundaries(w, np.arange(len(w)))
    assert Scope.make(b).close(3, 4) == (0, 6)
    w = "One end . The next .".split()
    s = Scope.make(boundaries(w, [0, 1, 2, 2, 3, 4]))
    assert s.close(2, 3) == (2, 4) and s.close(1, 2, True) == (0, 6)
    assert s.close(4, 5, True) == (0, 6)
