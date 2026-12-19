from types import SimpleNamespace

import numpy as np
import pytest

from src.data import CACHE
from src.read import decode

pytest.importorskip("mlx.core")
from src.net import Net
from src.split import (
    Blocks,
    SplitReader,
    batch_decode,
    combine,
    compress,
    expand,
    load,
    prepare,
    store,
)


def test_vector_span_decode():
    rng = np.random.default_rng(48)
    size = 23
    lengths = rng.integers(2, 89, size)
    qs = rng.integers(4, 22, size)
    sample = rng.normal(size=(size, (qs + lengths).max(), 2)).astype("f")
    tokens = np.concatenate([np.arange(n) for n in lengths])
    off = np.column_stack([tokens, tokens + 1])
    ptr = np.r_[0, np.cumsum(lengths)]
    doc = Blocks(None, ptr, offset=off, ends=lengths - 1)
    actual = batch_decode(sample, doc, np.arange(size), qs, lengths)
    for j in range(len(lengths)):
        n = lengths[j]
        sequence = [0] * qs[j] + [1] * (n - 1) + [None]
        enc = SimpleNamespace(
            sequence_ids=sequence, offsets=[(0, 0)] * qs[j] + list(off[ptr[j] : ptr[j + 1]])
        )
        expected = decode(sample[j, : len(sequence)], enc, "a" * (n - 1))
        assert np.allclose(actual[j], expected)


def test_stored_channel_cost():
    x = np.random.default_rng(399).standard_normal((300, 384)).astype("e")
    for b in [4, 8, 16]:
        c, s = compress(x, b)
        assert c.nbytes == x.size * b // 8
        restored = expand(c, s)
        assert restored.dtype == np.float16 and restored.shape == x.shape
        if b == 16:
            assert np.array_equal(x, restored)
        else:
            assert np.all(abs(x - restored) <= 0.51 * s + 0.004)


@pytest.mark.skipif(
    not (CACHE / "reader" / "config.json").exists(), reason="requires local MiniLM snapshot"
)
def test_layer_zero_matches_full_for_aligned_inputs(tmp_path):
    net = Net("reader")
    texts = ["The west entrance opens at eleven.", "Rita spoke to Mo."]
    req = ["When does the entrance open?", "Who spoke?"]
    d = prepare(net, texts, "doc", 0)
    q = prepare(net, req, "query", 0)
    where = np.arange(2)
    h, mask, ids, types, legal = combine(q, d, where, where, True)
    # Layer zero has fixed absolute position offsets on the document. At exactly
    # 16 query tokens these must match an ordinary joined forward pass.
    assert legal.shape == ids.shape
    assert np.all(np.array(legal).sum(1) == d.length)
    padded = [" ".join(["who"] * 14)] * 2
    from src.read import SpanReader

    reader = SplitReader(net, d, 0)
    reader.begin(padded)
    assert np.all(reader.questions.length == 16)
    got = reader.run(where, where)
    full = SpanReader()
    want = full(list(zip(padded, texts, strict=True)), 8)
    np.testing.assert_allclose(want, got, atol=0.02)
    dst = tmp_path / "states.vzs"
    store(d, dst, 16, 0, "short")
    data, cut, anchor = load(dst)
    assert cut == 0 and anchor == "short"
    assert data.token is None
    assert np.array_equal(data.offset, d.offset) and np.array_equal(
        np.array(d.hidden), np.array(data.hidden)
    )
