import itertools

import numpy as np
import pytest

from src.folding import History
from src.paragraphs import blocks


def test_reappearing_sentence_costs_once():
    m = History([[(0,)], [(1,)], [(0, 1)]], [25, 7])
    assert m.unique.item() == 32
    assert m.hidden.item() == 25
    assert not m.pinned.item()
    with pytest.raises(ValueError):
        m.choose(m.utility([[1], [2], [3]]), cap=31)
    with pytest.raises(ValueError):
        m.choose(m.utility([[1], [2], [3]]), pin=True)


@pytest.mark.parametrize("seed", range(8))
def test_limited_rewrite_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 21
    lens = rng.integers(1, 30, n)
    v = [[(i,) for i in range(4)] + [()]] + [
        [tuple(sorted(rng.choice(n, size=rng.integers(1, 8), replace=False))) for _ in range(k)]
        for k in [12, 22]
    ]
    h = History(v, lens)
    u = [rng.normal(size=len(x)) for x in v]
    t = h.utility(u)
    costs = {}
    for i, j, k in itertools.product(*[range(len(x)) for x in v]):
        a, b, c = set(v[0][i]), set(v[1][j]), set(v[2][k])
        spent = sum(lens[x] for x in a | b | c)
        lost = sum(lens[x] for x in a - b) + sum(lens[x] for x in b - c)
        pin = a.issubset(b & c)
        assert h.unique[i, j, k] == spent and h.hidden[i, j, k] == lost and h.pinned[i, j, k] == pin
        costs[i, j, k] = (spent, lost, pin, t[i, j, k])
    for budget, pin, eps in itertools.product([100, None], [False, True], [0, 0.5, 1.5, None]):
        feasible = [
            (v, k)
            for k, (w, hid, p, v) in costs.items()
            if (budget is None or w <= budget) and (not pin or p)
        ]
        if not feasible:
            with pytest.raises(ValueError):
                h.choose(t, budget, pin, eps)
            continue
        best = max(feasible)[0]
        ok = [(costs[k][1], -v, k) for v, k in feasible if v >= best - (eps or 0.0)]
        r = h.choose(t, budget, pin, eps)
        assert r.index == min(ok)[2]
        assert r.regret <= (eps or 0.0) + 1.0e-12


def test_boundaries_preserve_condition_and_address():
    text = "Our contributions are as follows: • We test the first complete version of a method. • It works only if all three assumptions hold. Under ideal conditions our contributions are: • We can prove an additional result for this model."
    rows = list(blocks(text))
    assert len(rows) == 3
    assert rows[0][0].startswith("• We test")
    assert rows[-1][0].startswith("Under ideal")
    assert all(text[i : i + len(s)] == s for s, i in rows)


def test_refuse_invalid_inputs():
    with pytest.raises(ValueError):
        History([[(0, 1)], [(0,)], [(0,)]], [3, 4])
    with pytest.raises(ValueError):
        History([[(0,)], [(0, 0)], [(1,)]], [3, 4])
    with pytest.raises(ValueError):
        History([[(0,)], [(0,)], [(1,)]], [3, 4], 0)


def test_fold_and_restore_views():
    from src.progressive import compile_text, pack, read, unpack

    text = "This question concerns the opening date of the library. It will open in February of next year. The precise day still depends on the inspection."

    class Dummy:
        def plan(self, passages, title, both=False):
            return [[0], [0, 1], [0, 1, 2]], [[1], [0, 2], [0, 1]]

    record = unpack(pack(compile_text(text, "Library", Dummy(), writer="outline")))
    views = [read(record, i, "fold") for i in range(3)]
    assert views[1]["folded"] == [views[0]["text"]]
    assert views[2]["folded"] == ["The precise day still depends on the inspection."]
    assert read(record, 1, "history")["text"] == text
    assert views[2]["distinct_words"] == len(text.split()) == views[1]["distinct_words"]
    assert read(record, 3, "fold")["text"] == text
    assert read(record, 2, "certified")["text"] == text
    with pytest.raises(ValueError):
        read(record, 0, "fold", at=1.0)
    with pytest.raises(ValueError):
        unpack(pack({**record, "active": [[0], [1], [2, 2]]}))
