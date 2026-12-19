from itertools import product

import numpy as np
import pytest

from src.yarrow import K, classes, edit, inventory, measure, minimum_words, prepare, scores
from src.yarrow_report import contrast, diagnostics, split_losses


def plain(target, text):
    last = [0] * (len(text) + 1)
    for i, x in enumerate(target, 1):
        nxt = [i]
        for j, y in enumerate(text, 1):
            nxt.append(min(nxt[-1] + 1, last[j] + 1, last[j - 1] + int(x != y)))
        last = nxt
    return min(last)


def test_free_flanks_exhaustive_and_long_inputs():
    bank = [x for i in range(6) for x in product("ab", repeat=i)]
    for x, y in product(bank, repeat=2):
        assert edit(x, y) == plain(x, y)
    q = "a" * 92 + "b" * 103
    for t in (q, "z" * 30 + q + "z" * 31, q[:121] + "c" + q[122:], q[:72], q[::-1]):
        assert edit(q, t) == plain(q, t)


def test_exact_edges_and_overlapping_occurrences():
    assert minimum_words("an ember glowed", " ember ") == 3
    assert minimum_words(" an ember", " an") == 0
    assert minimum_words("b b b", "b b") == 2
    assert minimum_words("one   twoooo", "e   two") == 2
    assert minimum_words("one two", "missing") == 0


def example():
    passages = [
        "No,     said  “Léa”.",
        "By the lake—now.",
        "Soft",
        "Rain",
        "notable.",
        "A simple tale.",
    ] + ["XX"] * 14
    targets = [
        "no, said “léa”.",
        'said "léa"',
        "by the lake now",
        "said lea",
        "soft rain",
        "never said",
        "simple",
        "",
    ]
    origin = [0, 0, 1, 0, 2, 4, 0, 0]
    ranks = np.tile(np.arange(20), (8, 2, 1))
    ranks[:, 1] = ranks[:, 1, ::-1]
    return measure(passages, targets, origin, ranks)


def test_attribution_never_relabels():
    a = example()
    assert classes(a).tolist() == [1, 2, 3, 4, 5, 6, 0, 7]
    assert classes(a, True).tolist() == [1, 2, 3, 4, 6, 6, 6, 7]
    assert a["missing"].tolist() == [False] * 5 + [True, False, False]
    assert a["first"][:6].min() == 21 and a["first"][6].tolist() == [6, 15]
    dd = dict(a, methods=["first", "reverse"])
    row = list(split_losses("demo", dd))[2]
    assert row["unavailable"] == 7 and row["outside"] == 1 and row["k"] == 3
    assert list(diagnostics("demo", dd))[0]["cases"] == 1


def test_single_occurrence_inside_both_words_and_repeated():
    ids, row = inventory(prepare(["répéter répétée", "répétons"]), "répét", 1)
    assert ids == [0, 1] and row["counts"][0] == 2 and row["counts"][3] == 0
    assert row["minimum"] == 1 and row["distance"] == 1
    with pytest.raises(ValueError):
        inventory(prepare(["one"]), "two", -1)
    with pytest.raises(ValueError):
        measure(["a"] * 20, ["a"], [0], np.zeros((1, 1, 20), int))


def test_reselect_on_each_whole_book_draw():
    f = np.array([[[1, 21, 1]] * 30, [[21, 1, 1]] * 30])
    w = np.ones((*f.shape, len(K)))
    rates = scores(f, f, w).sum(1)
    comparison = list(contrast(rates, ["left", "right", "all"], "test", 1000))
    assert len(comparison) == 3 * len(K)
    for c in comparison:
        assert c["mine"] == 100 and c["best"] == 50 and c["lo"] == 0 and c["hi"] == 50
        assert c["simultaneous_lo"] == 0
