from src.anemone_effect import bound, compare
from src.anemone_many import Grid, Partial


def test_identical_excerpts_imply_no_advantage():
    d = Grid((0, 20), 0).complete([(2, 7)])
    f = (((1, 8),), ((0, 9),), ((0, 12),))
    for _, v in compare(d, f + f, 63, False):
        assert v["left"] == v["right"] == 0 and v["low"] < v["high"]
        assert v["unlocked"]


def test_one_answer_all_levels():
    # The first policy gets one hit, but which scale depends on the world.
    a = bound((1, 2))
    assert a[-1]["left"] == a[-1]["right"] == 1 and sum(v["left"] for v in a[:3]) == 0
    z = Partial.from_bits([(0, 14)], [1])
    f = (((0, 8),), ((0, 12),), ((0, 14),), ((3, 14),), ((0, 8),), ((0, 14),))
    rec = dict(compare(z, f, 55, False))
    assert rec["any", "mean"]["left"] <= rec["flagged", "mean"]["left"]


def test_ambiguous_all_zero_has_a_missed_location():
    d = Partial.from_bits([(0, 4), (12, 14)], [0, 0])
    f = (((0, 8),),) * 3 + ((),) * 3
    r = dict(compare(d, f, 0, False))
    assert r["any", "mean"]["left"] == 0 and r["any", "mean"]["right"] == 3
