import numpy as np
import pytest

from src.caper import analyze, choose, gate


def test_distinct_quality_tests_and_trial_mismatch():
    ref = np.full((4, 2, 4), 0.8)
    ref[3, :, 3] = np.nan
    x = np.repeat(ref[:, None], 3, axis=1)
    x[:, 1, 0, 2] = 0.70
    x[:, 2, 1, 1] = 0.789
    x[1, 0, 1, 0] = 0.79
    x[2, 0, 0, 1] = 0.79
    v, p = gate(x, ref, 4, 0.01)
    assert v.tolist() == [True, True, True, False]
    assert p[:3].tolist() == [[True, False, False]] * 3
    assert not p[3].any()
    z, a = gate(x, ref, 2, 0.0)
    assert z.all() and a[:, 1].all() and not a[:, 2].any()
    assert a[:, 0].tolist() == [True, False, False, True]


def test_reselect_on_each_article_draw_even_if_challenger_fails():
    prices = np.array([9.0, 2.0, 4.0, 8.0, 1.0])
    pool = np.array([0, 0, 1, 1, 1], bool)
    p = np.array(
        [
            [1, 1, 1, 1, 0],
            [1, 1, 0, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 0, 1, 1, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        bool,
    )
    chosen = choose(prices, p, pool)
    assert chosen.tolist() == [2, 3, 4, 2, -1, -1]
    y = np.ones((len(p), 5, 2, 4))
    y[:, 1, :, 0] = 0.9
    y[-1] = np.nan
    valid = np.array([1, 1, 1, 1, 1, 0], bool)
    result, counts = analyze(p, valid, chosen, prices, 0.5, y, focus=1, names=list("abcde"))
    assert result["draws"] == 5 and result["valid"] == 4 and result["mine"] == 3
    assert result["both"] == 2 and result["rival"] == 3 and result["winner"] == "c"
    assert result["quicker"] == result["twice"] == 1 and result["ceiling"] == 2
    assert result["speed"] == 2 and np.isclose(result["f1_lo"], -10.0)
    assert sum(c["draws"] for c in counts if c["name"] == "none") == 2
    with pytest.raises(ValueError):
        choose(-prices, p, pool)


def test_ties_and_no_supported_choice():
    price = np.ones(4)
    p = np.ones((4, 4), bool)
    mask = np.array([0, 1, 1, 1], bool)
    assert choose(price, p, mask).tolist() == [1] * 4
    z = choose(price, p, ~p[0])
    out, count = analyze(
        p, p[:, 0], z, price, 0.9, np.ones((4, 4, 2, 4)), focus=0, names=list("abcd")
    )
    assert out["winner"] == "none" and out["speed"] == out["f1_lo"] == ""
    assert len(count) == 1 and out["twice"] == 0 and out["mine"] == 3
