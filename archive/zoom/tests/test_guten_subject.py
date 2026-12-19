import numpy as np
import pytest

from experiments.guten_enroll import target_file
from src.guten import WIDTHS, center, nested
from src.guten_subject import Subject, lost


def test_positions_repeat_and_shortage():
    task = Subject(540, ([(17, 19, 0), (250, 252, 4)], [], [(0, 99, 0)]))
    assert np.array_equal(task.width(), [2, 541, 99])
    assert np.array_equal(task.fits(), [[1, 1, 1], [0, 0, 0], [0, 1, 1]])
    x = np.array([[0, 230], [0, 20], [0, 130]])
    m = task.score(center(x, task.n))
    assert np.array_equal(m[0], np.ones((2, 3)))
    assert not m[1].any()
    assert np.array_equal(m[2], [[0, 1, 1], [0, 0, 0]])
    assert np.array_equal(
        task.parent_hit(np.array([[0, 4], [0, 1], [1, 0]])), [[1, 1], [0, 0], [0, 1]]
    )


def test_one_core_each_side_of_tie():
    task = Subject(250, ([(20, 23, 1), (67, 75, 1), (94, 98, 1), (125, 132, 2)],))
    data = dict(
        left=np.array([[0, 80, 120]]),
        right=np.array([[80, 120, 165]]),
        parent=np.array([[1, 1, 2]]),
    )
    loc = np.array([[59.5, 102, 124.0]])
    active, offset, hits = task.events(data, loc)
    assert active.all()
    assert np.array_equal(offset[0], [[8, 16], [-8, -4], [1, 8]])
    assert np.array_equal(hits, task.score(center(loc, task.n)))
    data["parent"][0, 0] = 2
    with pytest.raises(ValueError):
        task.events(data, loc)


def test_words_missing():
    x = np.array([[0, 0, 0], [0, 8, 2], [68, 0, 47], [60, 12, 157]])
    z = lost(x)
    assert np.array_equal(z, [[0, 0], [8, 0], [4, 47], [0, 112]])
    assert np.array_equal((z == 0).all(-1), nested(x, 400))
    rng = np.random.default_rng(108)
    u = rng.integers(0, 200, (300, 3))
    for starts, amounts in zip(u, lost(u), strict=True):
        sets = [set(range(a, a + w)) for a, w in zip(starts, WIDTHS, strict=True)]
        assert amounts.tolist() == [len(sets[i] - sets[i + 1]) for i in range(2)]


def test_input_errors():
    for split in ("val", "test"):
        with pytest.raises(ValueError):
            target_file(dict(book="3", split=split))
    with pytest.raises(ValueError):
        Subject(240, ([(0, 241, 0)],))
    with pytest.raises(ValueError):
        Subject(240, ([(0, 1, 0), (0, 1, 0)],))
    with pytest.raises(ValueError):
        Subject(240, ([],)).score([[0, 0, 17]])
