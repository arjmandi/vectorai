from dataclasses import replace

import numpy as np
import pytest

from src.matching_read import CONTROLS, PROBES
from src.matching_release import BASE
from src.matching_score import BookPanel
from src.pursuit_score import merge
from src.tangent import Memory


def synthetic():
    owner = np.arange(406) % 4
    lengths = np.ones_like(owner)
    totals = np.ones((2, 4, 406, 6))
    totals[:, :, :, 5] = 48
    names = (*CONTROLS, "direct")
    original = BookPanel(names, totals, np.zeros((2, 5, 406, 4)), owner, lengths)
    menus = dict(
        derivative=[0],
        values=[1, 2],
        all_direct=[1, 2],
        published=[],
        competitors=[],
        same_bytes=[0, 1, 2],
        with_mask=[0, 1, 2, 3],
        direct=[3],
    )
    extra = dict(
        **vars(replace(original, methods=(*CONTROLS, "omp_fast_bf_balanced_paper"))),
        strength=PROBES,
    )
    labels = [
        dict(
            record=k,
            complete=1,
            total_heads=48,
            valid_heads=48,
            missing="",
            bytes_per_complete_book=399360,
        )
        for k in extra["methods"][3:]
    ]
    return original, menus, extra, labels


def test_source_and_storage():
    old, groups, more, labels = synthetic()
    expanded, pools = merge(old, groups, more, labels)
    assert expanded.methods[-1] == "omp_fast_bf_balanced_paper"
    np.testing.assert_array_equal(pools["published"], [4])
    np.testing.assert_array_equal(pools["same_bytes"], [0, 1, 2, 4])
    assert len(groups["published"]) == 0
    for changes in (
        dict(complete=0, missing="24.00", valid_heads=47),
        dict(bytes_per_complete_book=399362),
        dict(missing="24.01"),
    ):
        with pytest.raises(ValueError):
            merge(old, groups, more, [labels[0] | changes])
    with pytest.raises(ValueError):
        merge(old, groups, more | dict(owner=old.owner[::-1]), labels)


def data():
    rng = np.random.default_rng(9074)
    q = rng.normal(size=(64, 8)).astype("f")
    src = Memory(rng.normal(size=(203, 8)), np.zeros(203), rng.normal(size=(203, 8))).cast()
    return q, src


def test_recovery_and_bounded_matrix():
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    from experiments.pursuit_refit import recover
    from src.pursuit import correlate, prepare

    q, src = data()
    state = prepare(q, src)
    ids = np.arange(10)
    r = recover(q, src, ids, np.zeros(len(ids)))
    np.testing.assert_array_equal(r["columns"], state.exp[:, ids].numpy())
    np.testing.assert_array_equal(r["target"], state.target)
    np.testing.assert_array_equal(r["total"], state.total.numpy())
    z = torch.linspace(-1, 1, len(q))
    expected = (state.exp * z[:, None]).sum(0)
    torch.testing.assert_close(correlate(state.exp, z, 17), expected, rtol=1e-5, atol=2e-6)
    with pytest.raises(ValueError):
        prepare(q, src, 0)


@pytest.mark.parametrize("policy", ["fast", "full"])
def test_reference(policy):
    pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    if not (BASE / "omp.py").is_file():
        pytest.skip("Optional pinned research source")
    from experiments.pursuit_parity import measure

    q, src = data()
    rec, _ = measure(q, src, 16, q[:9], 612, policy)
    assert rec["changed"] == rec["permuted"] == 0
    assert rec["held_drift"] < 1e-5


def test_unpack_and_policy_names():
    pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    from experiments.pursuit_read import intended
    from experiments.pursuit_refit import writers

    assert len(intended("fast") | intended("full")) == 14
    item = dict(
        omp_fast_fp_tuned_k=np.ones((256, 32), "e"),
        omp_fast_fp_tuned_b=np.zeros(256, "e"),
        omp_fast_fp_tuned_v=np.zeros((256, 32), "e"),
    )
    assert list(writers(item)) == ["omp_fast_fp_tuned"]
    with pytest.raises(ValueError):
        writers(item | dict(omp_fast_fp_tuned_k=np.ones((256, 32), "f")))
