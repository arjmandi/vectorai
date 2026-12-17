from src.anemone_many import Partial
from src.aster import Labels, answer, cover, maximal_negative, min_yes, unresolved


def test_symmetric_difference_alone_does_not_suffice():
    frames = (((0, 2), (4, 7)), ((0, 2),))
    d = Labels.make(frames)
    assert unresolved(d.frames, 0, 0) == 3
    for truth in [(4, 6), (0, 1)]:

        def ask(x, truth=truth):
            return x[0] <= truth[0] and truth[1] <= x[1] or x[0] <= 4 and 6 <= x[1]

        delta, taken = d.choose("long", ask)
        assert delta == ((1,) if truth == (4, 6) else (0,))
        assert len(taken) == 2
    state = d.known(Partial.from_bits([(4, 8)], [0]))
    assert unresolved(d.frames, *state) == 0
    assert answer(d.frames, *state) == (0,)


def test_all_negative_probes():
    assert list(maximal_negative([(0, 8), (8, 10)], [(0, 1), (3, 5), (2, 6), (7, 8)])) == [
        (1, 4),
        (4, 7),
        (8, 10),
    ]
    assert list(maximal_negative([(0, 2)], [(0, 1), (1, 2)])) == []
    assert list(maximal_negative([(0, 2)], [(0, 2)])) == [(0, 1), (1, 2)]


def test_dual_cover():
    assert cover([(0, 3), (4, 7)], [(0, 5), (4, 8), (0, 9)]) == 1
    assert cover([(0, 3), (4, 7)], [(0, 5), (4, 8)]) == 2
    assert cover([(0, 3), (4, 7)], [(0, 5), (4, 6)]) is None
    assert min_yes(7, [1, 3, 6]) == 2
    assert min_yes(7, [3, 1]) is None


def test_common_run_can_cancel():
    d = Labels.make((((0, 2), (3, 4)), ((0, 2), (7, 8))))
    o = (0,)
    assert d.certificate(o, [(0, 2)], [(2, 8)]) == 1
    assert d.certificate(o, [], [(3, 4), (7, 8)]) == 2
    assert d.certificate(o, [], [(2, 8)]) == 1
    assert d.certificate(o, [], [(2, 8)], (0, 6)) == 0


def test_identical_displays_and_a_strict_subset():
    d = Labels.make((((0, 2),), ((3, 7),), ((0, 2),), ((3, 6),)))
    assert not unresolved(d.frames, 0, 0) & 1
    assert d.choose("long", lambda x: False) == ((0, 0), ((3, 7),))
    assert d.choose("short", lambda x: True) == ((0, 0), ((3, 6),))
