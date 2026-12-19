from dataclasses import replace

import numpy as np
import pytest

from src import daisy
from src.daisy_read import CHUNK, restore, segments
from src.petal_store import record


def test_independent_chunk_ends():
    parts = segments(dict(part="train", prompts=CHUNK * 2 + 1, sha="p"), "q")
    assert [b.shape[0] for b in parts] == [CHUNK, CHUNK, 1]
    assert len({b.output for b in parts}) == 3
    assert parts[0].stop == parts[1].start and parts[-1].stop == 2 * CHUNK + 1


def test_hidden_swap_or_rounding_stops_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(daisy, "HOME", tmp_path)
    (b,) = segments(dict(part="train", prompts=2, sha="a"), "z")
    v = np.arange(216, dtype="f").reshape(2, 36, 3)
    r = record(
        b.output,
        b.inputs("1"),
        dict(
            part="train",
            start=0,
            stop=2,
            prompts=2,
            checks=1,
            logical=3,
            attention=4,
            physical=3,
            runtime="1",
            max_all=0.0,
            changed=0,
        ),
        v,
    )
    data = dict(
        lookup=np.array([[1, 0, 0, 0]]), words=np.array([[0, 5, 5, 5]]), ptr=np.array([0, 2, 3])
    )
    out = restore(data, [b], [r])
    assert np.array_equal(out.values[out.lookup[0, 0]], v[1])
    for altered in (
        dict(r, max_all=1e-8),
        dict(r, changed=1),
        dict(r, sha="x"),
        dict(r, runtime="2"),
        dict(r, logical=4),
    ):
        with pytest.raises(ValueError):
            restore(data, [b], [altered])
    with pytest.raises(ValueError):
        replace(b, setup="new").verify(r)
