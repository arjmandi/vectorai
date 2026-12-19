from itertools import permutations

import numpy as np
import pytest

from src.guten_labels import (
    CONTRACTS,
    RULES,
    candidates,
    choices,
    compatible,
    count_possible,
    discounted,
    get_ranks,
    inspect,
    label_stats,
    maximize,
    ranks,
    table_checks,
    tokenize,
)


def test_lattice_even_with_rounding():
    assert not count_possible(6459, 3000)
    assert count_possible(6460, 3000)
    assert count_possible(0, 3000) and count_possible(10000, 3000)
    for n in (10, 47, 114):
        for hits in range(n + 1):
            assert count_possible(round(10000 * hits / n), n)


def test_discount_increment_must_be_inside_the_interval():
    for start, end in ((1, 2), (2, 5), (3, 5), (5, 10), (10, 20)):
        rng = np.random.default_rng(start)
        for _ in range(25):
            ranks0 = rng.integers(0, 21, 159)
            a, da = discounted(ranks0, start)
            b, db = discounted(ranks0, end)
            values = [round(x.mean() * 1.0e4) for x in (a, b, da, db)]
            assert compatible(start, end, *values)["overlap"]
    result = table_checks()
    assert len(result) == 34
    demo = next(r for r in result if r["row"] == "topo")
    assert not demo["overlap"] and demo["allowed_low"] > 2.20 and demo["rounded_high"] <= 2.09
    assert {r["row"] for r in result if not r["overlap"] and r["report"] == "Topo"} == {
        "recursive",
        "proposition",
        "moc",
        "topo",
    }
    assert [(r["row"], r["a"]) for r in result if not r["overlap"] and r["report"] == "LGMGC"] == [
        ("semantic", 1),
        ("lumber", 10),
    ]


def test_exact_integer_maxima_even_at_a_tie_or_sub_ulp_gap():
    den = np.array([[[4, 6, 8], [1000000000, 1000000001, 6]]] * 4, np.int64)
    num = np.array([[[2, 3, 3], [999999999, 1000000000, 0]]] * 4, np.int64)
    assert num[0, 1, 1] / den[0, 1, 1] == num[0, 1, 0] / den[0, 1, 0]
    assert maximize(num, den)[2].tolist() == [[True, True, False], [False, True, False]]
    den[..., 0] = 0
    with pytest.raises(ValueError):
        maximize(num, den)


def test_subsequence_substitution_can_remove_a_perfect_target():
    passages = ["A B here", "Many unrelated words go here and then A B C at the end", "No"]
    x, y = candidates(passages, ["A B C"])
    picks = maximize(x, y)
    assert picks[:, 0].argmax(axis=-1).tolist() == [0, 1, 0, 0]
    origin = np.array([1])
    s = np.array([[False, True, False]])
    stats = label_stats(s, origin, x, picks)
    assert stats["all_disjoint"][:, 0].tolist() == [True, False, True, True]
    ids = np.array([[[0, 1, 2]]])
    out = get_ranks(ids, s, origin, picks)
    assert out[CONTRACTS.index("lcs_f"), 0, 0, 0] == 1
    assert out[CONTRACTS.index("fill_lcs_f"), 0, 0, 0] == 2
    assert out[0, 0, 0, 0] == 2


def test_google_scores_repetitions_ties_and_non_ascii():
    from rouge_score.rouge_scorer import RougeScorer

    baseline = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    assert tokenize("O'Neil-3.2 grew café.") == ["o", "neil", "3", "2", "grew", "caf"]
    docs = ["real repeat repeat", "AC-àßZ!", "One", "real repeat repeat", "a", "b 20 30"]
    gold = ["REAl, repeat... repeat", "a b a", "one", "nothing", "àßZ! a 30"]
    ids = np.array([0, 5, 2, 1, 2])
    num, den = candidates(docs, gold)
    winners = maximize(num, den)
    assert inspect(docs, gold, ids, num, den, winners, baseline) >= len(gold)
    for i, ref in enumerate(gold):
        for j, text in enumerate(docs):
            s = baseline.score(ref, text)
            val = [
                s["rougeL"].fmeasure,
                s["rougeL"].recall,
                s["rouge1"].fmeasure,
                s["rouge2"].fmeasure,
            ]
            np.testing.assert_allclose(num[:, i, j] / den[:, i, j], val, atol=1.0e-13)


def test_bounds_treat_one_target_as_fixed_through_all_ranks():
    rankings = np.array([list(permutations(range(5), 3))], int)
    target = np.array([[True, False, True, False, False]])
    primary, best, worst = choices(target, rankings)
    alternative = [ranks(np.arange(5)[None] == j, rankings) for j in (0, 2)]
    np.testing.assert_array_equal(primary, alternative[0])
    for width in (1, 2, 3):
        flags = [discounted(k, width)[0] for k in alternative]
        assert np.array_equal(discounted(best, width)[0], np.max(flags, axis=0))
        assert np.array_equal(discounted(worst, width)[0], np.min(flags, axis=0))
    broken = rankings.copy()
    broken[0, 0, 2] = broken[0, 0, 0]
    with pytest.raises(ValueError):
        get_ranks(broken, target, np.array([0]), np.stack([target] * len(RULES)))
