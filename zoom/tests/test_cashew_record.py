from types import SimpleNamespace

import numpy as np
import pytest


def test_reorder_excludes_both_special_tokens_and_padding():
    pytest.importorskip("mlx.core")
    from src.cashew_record import unpack

    lengths = np.array([7, 3, 7, 9, 1, 13])
    ptr = np.r_[0, np.cumsum(lengths)]
    z = np.broadcast_to(np.arange(ptr[-1])[:, None], (ptr[-1], 384)).astype("f2")
    blocks = []
    for group in np.split(np.argsort(lengths, kind="stable"), [3, 5]):
        block = np.full((len(group), 16, 384), -1, "f2")
        for r, i in enumerate(group):
            block[r, 1 : 1 + lengths[i]] = z[ptr[i] : ptr[i + 1]]
        blocks.append(block)
    np.testing.assert_array_equal(unpack(blocks, ptr), z)
    with pytest.raises(ValueError):
        unpack(blocks[:-1], ptr)
    with pytest.raises(ValueError):
        unpack([block[:, :5] for block in blocks], ptr)


class Net:
    def predict(self, ids, types):
        h = ids + np.arange(ids.shape[1]) + types
        return np.stack([np.cos(h * 0.4), np.sin(h * 0.81)], axis=2).astype("f")


def test_full_matches_original_with_long_passage_and_partial_batch():
    pytest.importorskip("mlx.core")
    from src.aperture import Source
    from src.cashew_read import extract
    from src.mint import direct
    from src.squadshifts_device import read
    from src.yew import Work, convert

    n = 67
    rng = np.random.default_rng(202612)
    length = np.array([9, 1, 29, 400, 5, 49, 6, 25])
    dptr = np.r_[0, np.cumsum(length)]
    qptr = np.r_[0, np.cumsum(rng.integers(1, 21, n))]
    bank = SimpleNamespace(
        qp=qptr, dp=dptr, word=rng.integers(1, 140, qptr[-1]), token=rng.integers(55, 523, dptr[-1])
    )
    pages = [" a " * k for k in length]
    offset = np.concatenate([np.arange(k) for k in length]) * 3
    spans = np.column_stack([offset, offset + 3])
    source = Source(dptr, bank.token, spans, None, np.empty(0))
    i = rng.permutation(n)
    rank = np.arange(n) % 8
    ids = np.tile(np.arange(8), (n, 1))
    w = Work.make(bank, ids, i, rank)
    net = Net()
    guess, peak, padded, total = extract(w, net)
    raw = convert(w, guess, spans, pages)
    questions = [bank.word[qptr[a] : qptr[a + 1]] for a in i]
    expected = read(net, source, pages, questions, w.page, rank)
    np.testing.assert_array_equal(raw, expected)
    assert total == expected[:, 6].sum() <= padded and w.full().max() == 384
    for a in range(n):
        p = w.packet(np.array([a]))
        scores = net.predict(p.ids, p.types)[0]
        rows = np.concatenate([scores[:1], scores[p.doc[0]]])
        assert peak[a] == pytest.approx(direct(rows, guess[a])[1], abs=1e-10, rel=1e-8)


def test_quote_is_half_open_and_origin_relative():
    pytest.importorskip("mlx.core")
    from src.cashew_read import quotes

    z = np.array([[[0, 2], [1, 2]], [[0, 1], [0, 2]]])
    starts = np.array([0, 2])
    s = np.array([[0, 3], [4, 7], [1, 4], [12, 20]])
    assert quotes(z, starts, s).tolist() == [[[0, 7], [4, 7]], [[1, 4], [1, 20]]]
    for v in ([[[0, 0]]], [[[-1, 1]]], [[[0, 1.5]]]):
        with pytest.raises(ValueError):
            quotes(np.asarray(v), starts[:1], s)
