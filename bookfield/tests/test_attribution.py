import numpy as np
import pytest

from experiments.attribution import (
    check,
    combined,
    compare,
    decisions,
    passage_masks,
    pooled,
    ranks,
)
from experiments.attribution_search import grids, response_scores
from experiments.attribution_words import decode
from src.field import analytic, basis, solve_grid
from src.memory import coefficients, pack, rotation, unit
from src.tokenflow import index, table


def test_strict_margin_and_multiple_gold():
    ref = np.array([[6.0, 4, 3, 1, 0], [5.0, 4, 2, 2, 0]])
    score = np.array([[6.0, 4.1, 2.5, 1.5, 0], [5.0, 4, 1.9, 2, 0]])
    a, b = decisions(score, ref, [{0, 3}, {1, 3}])
    assert (a["any1"], a["any3"], a["all3"], a["same3"], a["certified"]) == (1, 1, 0, 1, 1)
    assert (b["rank"], b["any3"], b["all3"], b["same3"], b["certified"]) == (2, 1, 1, 0, 0)
    assert ranks(ref)[1, 2] == 2
    exact_tie = np.array([[6.0, 4.0, 2.0, 2.0, 0.0]])
    assert decisions(exact_tie, ref[:1], [{0}])[0]["certified"] == 0
    with pytest.raises(ValueError):
        decisions(score, ref, [{0}, set()])


def test_pooled_scores_match_single_request():
    rng = np.random.default_rng(568)
    x = rng.normal(size=(11, 384))
    ends = np.array([0, 5, 7, 11])
    code = pack(unit(rng.normal(size=(12, 384))))
    truth = []
    for req in np.split(x, ends[1:-1]):
        truth.append(unit(req.mean(0)) @ rotation() @ unit(coefficients(code)).T)
    np.testing.assert_allclose(response_scores(x, ends, code), truth, rtol=0, atol=2e-15)
    with pytest.raises(ValueError):
        pooled(x, np.array([0, 5, 4, 11]))


def test_grid_tiling_uses_identical_curves():
    rng = np.random.default_rng(30)
    p = rng.uniform(-2.5, 2.5, (3, 6, 4)).astype("f")
    c = rng.normal(0, 0.1, (3, 6, 9)).astype("f")
    for n in (2, 17, 33):
        a, b = grids(p, c, n, cap=3 * n)
        np.testing.assert_allclose(a, solve_grid(c @ basis(n)), rtol=0, atol=1e-6)
        np.testing.assert_array_equal(
            b, solve_grid(analytic(p[..., None, :], np.linspace(-1, 1, n, dtype="f")))
        )


def test_identity_readout_without_neighbors():
    rows = np.array([[0, 7, 4], [2, 1, 3], [7, 4, 5], [0, 2, 7]], dtype="u1")
    w = np.vstack([np.eye(3, dtype="f"), np.zeros((1, 3), dtype="f")])
    v = np.eye(3, dtype="f")
    y = decode(index(rows, 3), table(3, 33, "identity"), w, v, block=3)
    np.testing.assert_array_equal(y, rows.argmax(1))


def test_negation_replaced_removed_and_inserted():
    truth = np.array([1, 4, 2, 1, 0, 3, 2, 4])
    v = np.array([2, 4, 4, 3, 2, 3, 2, 4])
    offsets = np.array([0, 2, 4, 6, 8])
    m = passage_masks(v, truth, offsets, [1, 2])
    assert m["substituted"].sum() == 1
    assert m["removed"].sum() == 2
    assert m["inserted"].sum() == 1
    assert m["negative_clean"].tolist() == [False, False, False, True]
    a, b = combined([[0, 2, 3], [0, 1, 2]], [{1, 3}, {1}], m)
    assert (a["protected_negative"], a["exact"], a["eligible"]) == (1, 1, 1)
    assert (b["protected_negative"], b["retrieved_negative"], b["exact"]) == (0, 1, 0)


def test_passages_with_no_negative_word_cannot_satisfy_hard_subset():
    v = np.array([1, 3, 3, 3])
    m = passage_masks(v, v, np.arange(5), [1])
    row = combined([[1, 2, 3]], [{0, 2}], m)[0]
    assert row["eligible"] == row["protected"] == 1 and row["protected_negative"] == 0


def test_equal_title_weight_paired_bootstrap():
    res = compare([np.ones(8), [0, 0]], [np.zeros(8), [1, 0]])
    assert res["wins"] == 8 and res["losses"] == 1
    assert (res["mean"], res["lo"], res["hi"]) == (25, -50, 100)
    with pytest.raises(ValueError):
        compare([[1], [1]], [[0], [1, 1]])
    with pytest.raises(ValueError):
        check(False, 13)


def test_probe_adjustment_uses_training_units():
    from experiments.attribution_probe import change_units

    rng = np.random.default_rng(433)
    x = rng.normal(size=(83, 4))
    y = rng.normal(12, 2, (83, 4))
    w = rng.normal(size=(5, 3))
    for scale in [True, False]:
        out = change_units(w, (x.mean(0), x.std(0)), (y.mean(0), y.std(0)), scale)
        z = x - x.mean(0)
        if scale:
            z *= y.std(0) / x.std(0)
        yhat = (z + y.mean(0)) @ w[:-1] + w[-1]
        np.testing.assert_allclose(x @ out[:-1] + out[-1], yhat, atol=5e-6)


def test_control_matrix_has_one_parameter_set_per_row():
    from experiments.attribution_probe import READS, controls

    stats = {k: (np.zeros(3), np.ones(3)) for k in READS}
    weights = {k: np.ones((4, 2)) for k in [*READS, "centered"]}
    tests = list(controls(weights, stats))
    assert len({name for name, _, _ in tests}) == len(tests) == 17
    assert {name for name, _, _ in tests} >= {f"{k}_{j}" for k in READS for j in READS}
    assert weights["direct"][-1].sum() == 2


def test_monotone_equilibrium_and_saturation():
    from experiments.attribution_checks import solve64
    from src.field import WEIGHTS

    x = np.array([[2.5, -0.38, 0.68, 1.78], [1.75, 0.64, 0.99, 0.94]], dtype="d")
    a, b = x @ WEIGHTS
    c, d = solve64(x)
    assert a > b and c < d
    np.testing.assert_array_less(solve64(x), solve64(x + 0.01))


def test_shortened_affine_probe():
    from experiments.attribution_probe import center_probe

    rng = np.random.default_rng(16)
    x = rng.normal(size=(890, 6)).astype("f")
    y = rng.normal(size=(890, 8)).astype("f")
    w = center_probe(x, y)
    np.testing.assert_allclose(x.mean(0) @ w[:-1] + w[-1], y.mean(0), atol=5e-7)


def test_constant_coordinate_cannot_silently_decode_padding():
    from experiments.attribution_probe import change_units

    x = np.array([[1.0, 2.0, 3.0], [1.0, 4.0, 5.0], [1.0, 6.0, 2.0]])
    y = 2 * x - 3
    w = np.vstack([np.eye(3), np.ones(3)]).astype("f")
    with np.errstate(all="raise"):
        out = change_units(w, (x.mean(0), x.std(0)), (y.mean(0), y.std(0)), True)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(x @ out[:-1] + out[-1], y + 1)
    w[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid model input"):
        decode(np.zeros((1, 3), dtype=int), np.zeros(4096), w, np.eye(3))
