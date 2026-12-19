from experiments.zinnia_check import check_page
from src.crocus import Evidence, actual, words
from src.crocus_orders import Six, signature
from src.zinnia import DISPUTE, PIECE, SHARED, Planner, atom_list, candidates, intersection, merge


def test_a_positive_does_not_name_one_hit():
    f = (((0, 2),),) * 3 + (((1, 3),),) * 3
    q = ((0, 2), (1, 3))
    assert words(q) == 3 and not actual(((0, 3),), q)
    assert intersection(*[f[i] for i in (0, 3)]) == ((1, 2),)
    assert merge(f[0], f[3]) == q
    a = candidates(Evidence(), f)
    assert a[q] & DISPUTE and a[((1, 2),)] & SHARED
    assert Evidence().add(q, False).needs(f)[0] == (0, 0, 0)
    assert Evidence().add(q, True).needs(f)[0] == (None, None, None)
    assert Evidence().add(((1, 2),), True).needs(f)[0] == (0, 0, 0)


def test_over_budget_union_and_zero_mass():
    f = (((0, 100), (100, 220)),) * 3 + (((500, 610),),) * 3
    a = candidates(Evidence(), f)
    assert all(words(q) <= 224 for q in a) and a[((0, 100),)] & PIECE
    p = Planner(f, atom_list([(20, 28), (20, 28), (200, 201)], [1, 2, 0]))
    assert p.atoms == ((20, 28, 3),)
    s = Evidence().add(f[0], False)
    assert p.choose(s)[2][PIECE, 0].mass == 0
    assert p.run("full", 0, lambda q: actual(((510, 540),), q))[0].delta == (-1, -1, -1)


def test_all_screens_match_the_earlier_independent_policy():
    f = (((0, 1),), ((0, 2),), ((0, 3),), ((2, 3),), ((0, 1), (2, 3)), ((0, 1), (1, 3)))
    p = Planner(f, ((0, 1, 1), (0, 3, 7), (1, 3, 4), (2, 3, 2)))
    obj = Six(f, {signature(f, ((a, b),)): m for a, b, m in p.atoms})
    for i, k in enumerate(("calls", "words", "blend")):
        for t in [(), ((0, 1),), ((1, 2),), ((0, 3),), ((0, 1), (2, 3))]:

            def ask(q, t=t):
                return actual(t, q)

            assert obj.run("adaptive_" + k, ask) == p.run("screen", i, ask)[0]


def test_empty_equal_and_exhaustive_histories():
    assert not Planner(((),) * 6, ()).run("full", 0, lambda q: 1 / 0)[0].count
    v = check_page(3, (), 12)
    assert v["changes"] and v["questions"] and v["empty"]
