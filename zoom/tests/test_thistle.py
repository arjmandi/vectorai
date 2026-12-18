from itertools import combinations, product
from random import Random

from src.bluebell import paths
from src.lilac import Input
from src.thistle import Page, absent, ceiling, independent, minimum, observed, witness


def test_graph_exact():
    for mask in range(1 << 10):
        edges = [p for i, p in enumerate(combinations(range(5), 2)) if mask >> i & 1]
        graph = [0] * 5
        for a, b in edges:
            graph[a] |= 1 << b
            graph[b] |= 1 << a
        expected = max(
            k.bit_count() for k in range(32) if not any((k >> i) & (k >> j) & 1 for i, j in edges)
        )
        assert len(independent(graph)) == expected


def brute(choices, required):
    n = sum(map(len, choices))
    best = None
    for selection in range(1 << n):
        cost = covered = p = 0
        for row in choices:
            used = 0
            for words, mask in row:
                if selection >> p & 1:
                    covered |= mask
                    used += words
                p += 1
            cost = max(cost, used)
        if covered & required == required and (best is None or cost < best):
            best = cost
    return best


def test_disjoint_covers():
    rng = Random(4701)
    for _ in range(256):
        x = [
            [(rng.randrange(1, 9), rng.randrange(64)) for _ in range(rng.randrange(1, 4))]
            for j in range(4)
        ]
        goal = rng.randrange(64)
        assert minimum(x, goal)[0] == brute(x, goal)
    assert minimum([[(2, 1), (3, 2)], [(4, 2)]], 3) == (4, ((0,), (0,)))
    assert minimum([[(3, 1)], [(6, 1)]], 3) == (None, None)
    assert minimum([[(2, 1)], [(2, 1)]], 0)[0] == 0


def test_group_packing():
    groups = [(0, 1), (2,), (3,), (4, 5), (6,)]
    keys = [(s,) for s in "ababccd"]
    r = ceiling(groups, keys, [1, 1, 0, 0, 1, 0, -1])
    assert [r[k] for k in ("outside", "inside_conflict", "external_loss", "possible")] == [
        1,
        1,
        1,
        2,
    ]
    rng = Random(169)
    for _ in range(200):
        labels = [rng.randrange(-1, 3) for _ in keys]
        current = [(rng.randrange(4),) for _ in keys]
        best = max(
            sum(all(p[current[i][0]] == labels[i] for i in g) for g in groups)
            for p in product(range(3), repeat=4)
        )
        assert ceiling(groups, current, labels)["possible"] == best


def test_exact_spelling_in_either_direction():
    assert not absent(("No", "one."), ("Then", "No", "one.", "arrived"))
    assert absent(("No", "one."), ("No", "one", "arrived."))
    assert absent(("No", "one."), ("no", "one."))
    x = [Input("It did " + m + "arrive. We hid.", "Was it there?") for m in ("not ", "")]
    pages = [Page.make(r, paths(r)) for r in x]
    pairs, options = witness(pages)
    assert pairs == [(0, 1)]
    assert minimum(options, 1)[0] == 3
    assert observed(pages, options) == [0, 1, 1, 1]


def test_history_and_edit_tallies():
    import numpy as np

    from src.thistle_panel import evaluate, report

    records = [
        dict(PassageID=1, QuestionID=1, PassageEditID=i, sentence2="Did it arrive?", label=y)
        for i, y in [(0, "yes"), (2, "no"), (3, "yes")]
    ]
    supplied = [Input(s, "Did it arrive?") for s in ("It came.", "It did not come.", "It arrived.")]
    answers = np.zeros((3, 4, 2), "i")
    answers[1, 1:, 0] = 1
    bounds, bins, count = evaluate(records, supplied, "test", answers)
    assert bounds[0]["possible"] == 0 and bounds[-1]["possible"] == 1
    assert {t["task"] for t in bins} == {"changing", "all"}
    rows, edits = report(**count, part="test", draws=25)
    assert any(
        r["width"] == 48 and r["outcome"] == "joint_minus_direct" and r["hits"] == 1 for r in rows
    )
    assert any(
        r["width"] == 48
        and r["edit"] == "scope"
        and r["reader"] == "joint"
        and r["outcome"] == "correct"
        and r["exposure"] == "visible"
        and r["hits"] == 1
        for r in edits
    )
