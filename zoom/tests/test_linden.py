from itertools import product

import numpy as np
import pytest

from src.linden import RULES, literal, recipients
from src.native import extension
from src.pine import Layout
from src.rowan import Input


def test_flux_against_grounded_inverse():
    rng = np.random.default_rng(42)
    for n in range(1, 9):
        x = rng.normal(size=(n, 4)).astype("f")
        all_sets = np.array(list(product((True, False), repeat=n)))[:-1]
        ids = np.where(all_sets, np.arange(n), -1)
        for k, r in enumerate(RULES):
            y = extension("linden").messages(
                x, np.zeros(len(ids), int), np.full(len(ids), n), ids, k
            )
            for i, ix in enumerate(ids):
                goal = literal(x, ix, r)
                np.testing.assert_allclose(y[i], goal, rtol=2e-6, atol=2e-6)
                if r != "self":
                    got = y[i, :, :4] + y[i, :, 4:8] * y[i, :, 12:13] + y[i, :, 8:12] * y[i, :, 13:]
                    np.testing.assert_allclose(got.sum(0), x.sum(0), rtol=2e-6, atol=2e-6)
                    a = ix[ix >= 0]
                    if r == "flux":
                        expected = np.arange(n).clip(a[0], a[-1]) @ x
                        np.testing.assert_allclose(ix @ got, expected, rtol=2e-6, atol=3e-6)


def test_disjoint_intervals_and_normalized_moments():
    code = np.random.default_rng(42).normal(size=(800, 13)).astype("f")
    ids = np.array([[-1, 0, 380, -1], [-1, 6, 9, 119], [43, -1, -1, -1]])
    ns = np.array([381, 212, 51])
    starts = np.array([198, 122, 1])
    y = extension("linden").messages(code, starts, ns, ids, 0)
    for i in range(len(ids)):
        x = code[starts[i] : starts[i] + ns[i]]
        goal = literal(x, ids[i], "flux")
        np.testing.assert_allclose(y[i], goal, rtol=1e-5, atol=2e-5)
    assert np.array_equal(y[ids < 0], np.zeros_like(y[ids < 0]))
    with pytest.raises(ValueError):
        extension("linden").messages(code, starts, ns, ids[:, ::-1].copy(), 0)
    with pytest.raises(ValueError):
        extension("linden").messages(code, -starts, ns, ids, 0)


def test_batch_uses_original_coordinates_after_both_cuts():
    pack = Input.make([([3001, 3002], [4000, 4001, 4002]), ([11], [25])])
    path = Layout.make(pack, np.array([[1, 0, 2], [2, 0, 0]], "i"))
    a, b = recipients(pack, path)
    assert a[a >= 0].tolist() == [0, 2, 0]
    assert b[b >= 0].tolist() == [2, 0]
