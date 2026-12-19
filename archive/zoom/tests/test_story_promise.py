from itertools import product

import numpy as np
import pytest

from src.atlas import Atlas, digest
from src.story_field import tree
from src.story_order import chapter
from src.story_promise import allocate, blueprint


@pytest.mark.parametrize("seed", range(56))
def test_exact_stage_and_monotonicity(seed):
    rng = np.random.default_rng(seed)
    n = 9
    groups = np.repeat(np.arange(3), 3)
    cost = rng.integers(1, 5, n)
    bonus = (np.diff(groups) == 0) * rng.integers(0, 4, n - 1)
    model = tree(cost, rng.integers(0, 8, n), bonus, [(groups, 1.3, 4.0)])
    book = (5, 10, 16)
    local = (2, 4, 8)
    path, stats = blueprint(model, groups, book, local)
    children = [chapter(cost, model.rate, i, i + 3, local) for i in (0, 3, 6)]
    minimum = [0, 0, 0]
    for h, (b, c) in enumerate(zip(book, local, strict=True)):
        options = []
        for plan in product(
            *(range(m, len(row) + 1) for m, row in zip(minimum, children, strict=True))
        ):
            selected = []
            for row, p in zip(children, plan, strict=True):
                selected.extend(i for group in row[:p] for i in group)
            mass = int(cost[selected].sum())
            loads = np.bincount(groups[selected], cost[selected], minlength=3)
            if mass <= b and max(loads) <= c:
                options.append((model.utility(selected), mass))
        assert stats[h].utility == pytest.approx(max(options)[0])
        assert stats[h].maximum == max(n for _, n in options)
        minimum = stats[h].count
    text = " ".join("w" for _ in range(int(cost.sum())))
    a = Atlas(
        text,
        "test",
        digest(text.encode()),
        [["a", 3, True], ["b", 6, True], ["c", 9, True]],
        cost.tolist(),
        path.ranks().tolist(),
        model.rate.tolist(),
        "test",
    )
    d = Atlas.unpack(a.pack())
    for i, (b, c) in enumerate(zip(book, local, strict=True)):
        assert d.open(b, protect=c)["words"] == stats[i].words
    for b, c in product(range(19), range(11)):
        v = set(d.open(b, protect=c)["sentences"])
        assert v <= set(d.open(b + 1, protect=c)["sentences"])
        assert v <= set(d.open(b, protect=c + 1)["sentences"])
        for j in (1, 2, 3):
            pane = d.open(c, j, b, protect=c)
            assert not pane["overrun"]
            assert v & set(range(3 * j - 3, 3 * j)) <= set(pane["sentences"])


def test_invalid_or_tied():
    response = allocate([[(0, 0), (2, 1)], [(0, 0), (3, 1)]], 4)
    assert response.words == 3 and response.utility == 1 and response.count == [0, 1]
    for row in [[], [(1, 0)], [(0, 0), (2, float("nan"))], [(0, 0), (3, 1), (3, 1)]]:
        with pytest.raises(ValueError):
            allocate([row], 4)
    with pytest.raises(ValueError):
        blueprint(tree([1, 1], [1, 1], [1], []), [0, 1])
    with pytest.raises(ValueError):
        blueprint(tree([1, 1], [1, 1], [0], [([0, 0], 1.0, 1.0)]), [0, 1])


def test_exclude_unmatched():
    t = "a b c d"
    record = Atlas(
        t,
        "",
        digest(t.encode()),
        [["chapter", 2, True], ["rest", 4, False]],
        [1, 1, 1, 1],
        [0, 3, 1, 2],
        [5.0, 1.0, 3.0, 2.0],
        "toy",
    )
    assert record.open(4, protect=1)["words"] == 2
    assert record.open(4, protect=1, supplied_only=True)["words"] == 3
    assert record.open(1, 2, 4, protect=1, supplied_only=True)["overrun"] == 1
    assert record.open(1, 1, 4, protect=1, supplied_only=True)["overrun"] == 0
    f = tree([1] * 4, record.rates, [0] * 3, [])
    _, out = blueprint(f, [0, 0, 1, 1], (4,), (1,), [True, False])
    assert out[0].words == 3 and out[0].maximum == 3
    with pytest.raises(ValueError):
        blueprint(f, [0, 0, 1, 1], guard=[1])
