from itertools import product

import numpy as np

from src.acacia import documents
from src.azalea_scope import Guard
from src.banyan import Index, reduce_clauses, search
from src.guten import Shelf
from src.ironwood import runs


def test_all_locations_including_internal_repeated_letters_and_edge_spaces():
    shelf = Shelf.build(["aaaa b xyZ b", "İstanbul istanbul", "ab b b"])
    guard = Guard.from_shelf(shelf)
    index = Index(shelf, guard)
    for k in ("aa", "aa b", " b", "b ", " b ", "xy", "stan", "i̇s", "b b", "b a", " b x", "b z"):
        actual = index.locate(k)
        oracle = set()
        for u, v in zip(shelf.ptr[:-1], shelf.ptr[1:], strict=True):
            for a in range(u, v):
                for b in range(a + 1, v + 1):
                    ((txt,),) = documents(shelf, [((a, b),)])
                    if k in txt:
                        oracle.add((a, b))
        minimal = {
            (a, b)
            for a, b in oracle
            if not any((c, d) != (a, b) and a <= c < d <= b for c, d in oracle)
        }
        assert set(actual) == minimal


def test_search_can_only_win_by_moving_a_short_copy():
    z = search([(0, [(0, 1), (3, 4)]), (0, [(3, 5)]), (1, [(4, 6)])], (2, 3, 4))
    assert z.path[0] == {3, 4} and z.path[1] == {3, 4, 5}
    assert not search([(0, [(0, 1)]), (0, [(3, 5)])], (2, 3, 4)).path
    assert not search([(0, [])], (2, 3, 4)).path


def test_all_arbitrary_release_dates_with_repeated_and_overlapping_pieces():
    rng = np.random.default_rng(1284)
    for _ in range(120):
        n = 5
        a = rng.permutation(n)
        old = [set(a[:k]) for k in (1, 2, 4)]
        shelf = Shelf.build([" ".join(rng.choice(["a", "aa", "bb", "ab"], n))])
        guard = Guard.from_shelf(shelf)
        index = Index(shelf, guard)
        docs = documents(shelf, tuple(runs(x) for x in old))
        t = int(rng.integers(3))
        goal = rng.choice(("a", "b", "a a", "ab", "aa", "b b", "a b"))
        w = (1, 2, 4)
        queries = reduce_clauses(docs, goal, t)
        trial = search([(j, index.options(s, w[j])) for j, s in queries], w)

        def ok(x, w=w, shelf=shelf, goal=goal, t=t, docs=docs):
            if not all(len(x[j]) <= w[j] for j in range(3)):
                return False
            terms = documents(shelf, tuple(runs(xx) for xx in x))
            return any(goal in u for u in terms[t]) and all(
                any(s in u for u in terms[i]) for i, v in enumerate(docs) for s in v
            )

        if trial.path:
            assert ok(trial.path)
        else:
            assert not any(
                ok([{i for i, lvl in enumerate(levels) if lvl <= j} for j in range(3)])
                for levels in product(range(4), repeat=n)
            )
