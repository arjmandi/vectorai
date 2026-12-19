"""Input hygiene, address restrictions and fixed-schedule controls."""

import numpy as np
import pytest

from experiments.path_envelope import first
from experiments.path_fit import address
from experiments.path_timing import ARMS, choose_horizon, run_one, schedule
from src.path_inputs import MATCHES, descriptors


def panel():
    rng = np.random.default_rng(7633)
    docs = [
        "James saw the boy with red hair.",
        "A boy saw James at the fair.",
        "James bought a red book.",
        "Several books had blue covers.",
        "Tom brought his younger brother.",
        "The younger boy heard Tom.",
    ]
    questions = ["Who saw the boy?", "What did James buy?", "Who brought a brother?"]
    scores = {name: rng.normal(size=(3, 6)) for name in MATCHES}
    token = rng.uniform(size=(3, 6, 32)).astype("f2")
    sizes = np.array([8, 8, 7, 5, 8, 9])
    return docs, questions, scores, token, sizes


def test_order_independent_of_other_requests():
    docs, query, scores, t, v = panel()
    base = descriptors(docs, query, scores, t, v, 5)
    for i in range(len(query)):
        sl = slice(i, i + 1)
        subset = {k: x[sl] for k, x in scores.items()}
        a = descriptors(docs, query[sl], subset, t[sl], v, 5)
        for full, one in zip(base, a, strict=True):
            np.testing.assert_array_equal(full[sl], one)


def test_removing_labels_from_inference():
    args = panel()
    ids, x, u = descriptors(*args, width=4)
    assert x.shape == (3, 4, 126)
    assert u.shape == (3, 4, 32, 4)
    assert u.dtype == np.int8
    for j in (16, 18, 24, 43):
        with pytest.raises(ValueError):
            address(j, ids)
    with pytest.raises(ValueError):
        descriptors(*args, width=8)


def test_positions_permute_with_their_own_documents():
    docs, query, scores, t, v = panel()
    order = np.array([2, 5, 1, 3, 4, 0])
    ids, a, c = descriptors(docs, query, scores, t, v, 6)
    res, b, d = descriptors(
        [docs[j] for j in order],
        query,
        {k: x[:, order] for k, x in scores.items()},
        t[:, order],
        v[order],
        6,
    )
    np.testing.assert_array_equal(ids, order[res])
    np.testing.assert_allclose(a, b, rtol=2e-3, atol=1e-3)
    np.testing.assert_array_equal(c, d)


def test_horizon_selection_has_to_account_for_nonmonotonicity():
    z = np.array([[0.4, 0.001, 0.1, 0.02], [0.2, 0.09, 0.03, 0.01], [0.3, 0.04, 0.65, 0.0]])
    assert choose_horizon(z, 0.04) == (3, 2)
    steps, scores = first(z, 0.04)
    np.testing.assert_array_equal(steps, [1, 2, 1])
    np.testing.assert_allclose(scores, [0.001, 0.03, 0.04])
    with pytest.raises(ValueError):
        choose_horizon(z, 0.001)


@pytest.mark.parametrize("arm", ARMS)
def test_independent_comparison_modes(arm):
    policy = schedule(arm, 13, 11)
    r = run_one([0.3, 0.7], np.zeros((2, 4)), np.array([0.5, 0.5]), [1, 1], policy)
    if arm not in ("raw", "once"):
        assert 0 <= r[1] <= 0.005
    if arm == "raw":
        assert r[1] < 0
