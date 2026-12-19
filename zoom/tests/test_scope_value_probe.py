from itertools import product

import numpy as np
import pytest

from src.scope_value_probe import (
    crossfit,
    folds,
    pair,
    permutation,
    random_signs,
    refit_check,
    refit_matrix,
    significance,
    standard,
    targets,
)


def fixture():
    rng = np.random.default_rng(1284)
    who = np.repeat(np.arange(6), [5, 3, 7, 5, 4, 4])
    group = who % 3
    x = rng.normal(size=(len(who), 2, 8))
    x[:, :, 0] = 0.1
    x[:, :, -1] = [0.1, 0.3]
    x[:, :, 1] = 1000 + x[:, :, 1] * 1.0e-5
    y = rng.integers(0, 3, size=(len(who), 2))
    y[0, 0] = -1
    return who, group, x, y


def test_replicated_predictions_no_label_from_same_file():
    who, g, x, y = fixture()
    z = x[:, ::-1]
    direct = crossfit(who, g, y, x, [x, z])
    check = crossfit(who, g, y, x, [x, z], True)
    for a, b in zip(direct, check, strict=True):
        assert np.allclose(a, b, rtol=0, atol=1.0e-10)
    p, v, _ = direct
    assert np.array_equal(p[0], -p[1])
    assert np.array_equal(v[0], v[1, :, ::-1])
    switched = y.copy()
    switched[g == 1] = switched[g == 1, ::-1]
    alt = crossfit(who, g, switched, x, [x, z])
    for a, b in zip(direct[:2], alt[:2], strict=True):
        assert np.array_equal(a[:, g == 1], b[:, g == 1])
        assert not np.array_equal(a, b)
    leak = g.copy()
    leak[0] = 1
    with pytest.raises(ValueError):
        list(folds(who, leak, (y >= 0).all(1)))


def test_sign_matrix_matches_every_refit_in_small_population():
    who, g, x, y = fixture()
    signs = np.array(list(product((1, -1), repeat=6)))
    mat = refit_matrix(who, g, y, x)
    assert np.max(abs(mat - refit_matrix(who, g, y, x, True))) < 1e-12
    assert refit_check(mat, x, who, g, y, signs) < 1e-12
    rows = []
    for s in signs:
        copy = y.copy()
        changed = s[who] == -1
        copy[changed] = copy[changed, ::-1]
        z = crossfit(who, g, copy, x, [x])[0][0]
        rows.append((pair(targets(copy)[1]) * z).sum(-1))
    direct = np.asarray(rows)
    assert np.max(abs(direct - (signs @ mat.T) * signs[:, who])) < 1e-12
    score, tie = permutation(mat, who, y, signs, direct[0])
    valid = (y.min(1) >= 0) & (y[:, 0] != y[:, 1])
    verdict = significance(direct[:, valid])
    assert np.array_equal(score, valid.sum() + verdict.sum(1))
    assert np.array_equal(score, score[::-1])
    assert np.array_equal(tie, (verdict == 0).sum(1))


def test_identical_paired_inputs_have_no_assignment_signal():
    who, g, x, y = fixture()
    x[:, 1] = x[:, 0]
    odd, ind, _ = crossfit(who, g, y, x, [x])
    assert not odd.any() and np.array_equal(ind[:, :, 0], ind[:, :, 1])
    assert not refit_matrix(who, g, y, x).any()
    assert np.array_equal(random_signs(6, 23), random_signs(6, 23))
    assert significance(np.array([1e-11, 1e-10, -1e-9, 1e-5])).tolist() == [0, 0, -1, 1]
    k, z = standard(np.full((6, 4), 0.3), False)
    assert not z.any() and not k.apply(np.ones((5, 4))).any()


def test_positive_control_reverses_binary_decision():
    who, g, x, y = fixture()
    y[:] = np.array([0, 1])
    y[::3] = [1, 0]
    x[:] = 0
    x[:, :, 1] = y
    z, s, _ = crossfit(who, g, y, x, [x])
    assert np.array_equal(s[0].argmax(2), y)
    assert ((pair(targets(y)[1]) * z[0]).sum(1) > 0).all()
