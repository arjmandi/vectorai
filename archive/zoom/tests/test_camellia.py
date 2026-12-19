from itertools import product

import numpy as np

from src.azalea_scope import Guard, spread
from src.camellia import insert_cost, opportunity, overlap, parts, synthetic, tokens
from src.guten import Shelf


def test_set_inserts():
    for mask in product((False, True), repeat=6):
        w = {i for i, v in enumerate(mask) if v}
        runs = spread((j, j + 1) for j in w)
        for a in range(6):
            for b in range(a + 1, 7):
                assert insert_cost(runs, a, b) == len(w | set(range(a, b)))


def test_synthetic():
    z = list(synthetic())
    assert len(z) == 7 and [r["after"] for r in z] == [1, 1, 1, 0, 1, 0, 0]
    assert [r["suppressed"] for r in z].count(1) == 1 and sum(r["unresolved"] for r in z) == 2


def test_diagnostics():
    g = Guard.make("Not all the dogs but one came back.".split())
    q = parts(g, [(1, 4), (5, 8)], np.array([True]))
    assert q["broken"] == q["losses"] == q["lost"] == q["contrast"] == q["affected"] == 1
    assert parts(g, [(0, 3)], np.array([True]))["affected"] == 0


def test_repair_exact():
    g = Guard.make(["Home."] * 260)
    regions = ([(25, 80)], [(15, 50)], [(30, 90)])
    path = (((0, 45),), ((0, 48), (101, 163)), ((0, 78), (101, 208)))
    e = opportunity(g, [(43, 47, 0)], path, 0, regions)
    assert e["both"] == e["within5"] == e["append"] == e["rescued"] == 1 and e["visible"] == 0.5
    e = opportunity(g, [(35, 60, 0)], path, 1, regions)
    assert e["prior_cost"] == 60 and e["now_cost"] == 122
    assert e["keep"] == 1 and e["append"] == 0 and e["rescued"] == 1
    e = opportunity(g, [(150, 236, 0)], path, 1, regions)
    assert e["keep"] == 0 and e["prior_cost"] == 131 and e["no_core"]
    e = opportunity(g, [(50, 58, 0), (0, 37, 0)], path, 0, regions)
    assert e["hit"] == 1


def test_answers_are_separate():
    s = Shelf.build(["Book one", "book Two"])
    m = tokens(" ".join(s.chunks))
    e = overlap(s, [(0, 4)], "one book", m)
    assert e["complete"] == 0 and e["all_tokens"] == 1
    e = overlap(s, [(0, 2)], "book book", m)
    assert e["recall"] == 0.5 and e["max_recall"] == 1 and e["complete"] == 0
