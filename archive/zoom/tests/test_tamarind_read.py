import numpy as np
import pytest

from src.rowan_data import digest
from src.tamarind import DEPTHS, POOLS, WIDTH, Lexical, fingerprint
from src.tamarind_read import anchors, batches, open_record


def test_schedules_restore_original_addresses():
    lengths = np.tile([7, 3, 7, 9, 3, 12], 17)
    m = int(sum(lengths))
    x = Lexical(np.ones(m, int), np.r_[0, np.cumsum(lengths)], np.tile([1, 2], (m, 1)))
    for side in ("query", "doc"):
        order = batches(x, side)
        assert np.array_equal(np.concatenate(order), np.argsort(lengths, kind="stable"))
        for k, sub in anchors(x, side).items():
            assert np.array_equal(order[k], sub)
        assert len(anchors(x, side)) == (3 if side == "doc" else 2)


def test_archive_rejects_replaced_floats_and_wrong_shape(monkeypatch, tmp_path):
    monkeypatch.setattr("src.tamarind_read.HOME", tmp_path)
    f = tmp_path / "fit_doc.npy"
    y = np.ones((len(DEPTHS), len(POOLS), 13, WIDTH), "e")
    np.save(f, y)
    r = dict(
        part="fit",
        side="doc",
        sha=digest(f),
        bytes=f.stat().st_size,
        values=fingerprint(y),
        rows=13,
    )
    assert np.array_equal(open_record(r), y)
    with pytest.raises(ValueError):
        open_record(dict(r, rows=12))
    y[0, 0, 0, 0] = 2
    np.save(f, y)
    with pytest.raises(ValueError):
        open_record(r)
    with pytest.raises(ValueError):
        open_record(dict(r, sha=digest(f)))
