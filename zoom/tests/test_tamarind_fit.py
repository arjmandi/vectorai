import numpy as np
import pytest

from src.rowan_data import digest
from src.tamarind_fit import hashes, offset_labels, reopen


def test_block_offsets_use_document_counts_not_question_counts():
    y = offset_labels([(7, np.array([1, 0])), (3, np.array([0, 2, 2, 0])), (4, np.array([3]))])
    assert np.array_equal(y, [1, 0, 7, 9, 9, 7, 13])
    with pytest.raises(ValueError):
        offset_labels([(1, np.array([1]))])


def test_checkpoint_checks_both_file_and_parameter_values(tmp_path, monkeypatch):
    monkeypatch.setattr("src.tamarind_fit.HOME", tmp_path)
    f = tmp_path / "basis_6_mean.npz"
    p = dict(right=np.arange(4), left=np.eye(2))
    np.savez(f, **p)
    r = dict(
        depth=6, pool="mean", arrays=2, values=hashes(p), bytes=f.stat().st_size, sha=digest(f)
    )
    assert np.array_equal(reopen(r)["left"], np.eye(2))
    with pytest.raises(ValueError):
        reopen(dict(r, values=hashes(dict(p, right=np.zeros(4)))))
    with pytest.raises(ValueError):
        reopen(dict(r, sha=""))
