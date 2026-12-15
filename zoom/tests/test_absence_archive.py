from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from src.absence_archive import ROLES, Index, get, lookup, pack, put, record, unpack
from src.absence_broadcast import code
from src.absence_decision import propose
from src.absence_live import reply
from src.fact_codec import RELATIONS


@pytest.mark.parametrize("seed", range(50))
@pytest.mark.parametrize("many", [False, True])
def test_broadcast_matches_individual_queries(seed, many):
    rng = np.random.default_rng(seed)
    n = 2 + seed * 2
    shape = 6, n, len(RELATIONS), 2
    scores = rng.standard_normal(shape).astype("f")
    if seed % 2:
        scores = np.rint(scores)
    mask = rng.integers(0, 3, size=(6, n)) > 0
    mask[:, 0] = False
    mask[0] = False
    left = np.where(mask, np.arange(n) * 2, 0).astype("i")
    right = np.where(mask, left + 1, 0).astype("i")
    text = "éA" * n
    batch = SimpleNamespace(left=left, right=right)
    choice = SimpleNamespace(key="margin", cut=float(seed % 9 - 5), many=many)
    output = code(torch.from_numpy(scores), batch, choice)
    expected = [[] for _ in output]
    for i, t in enumerate(ROLES):
        offers = propose(scores[:, :, RELATIONS.index(t)], mask, left, right)
        for j, v in enumerate(offers):
            pos = reply(v, text, choice)[1]
            assert pos == lookup(output[j], i, len(text))
            expected[j].append(pos)
    for result, want in zip(output, expected, strict=True):
        assert unpack(result, len(text)) == tuple(want)
        assert record(want) == result


@pytest.mark.parametrize("value", [0, 1, 2, 127, 128, 255, 1 << 14, 1 << 24, (1 << 31) - 1])
def test_numbers(value):
    data = bytearray()
    put(data, value)
    assert get(data, 0) == (value, len(data))
    with pytest.raises(ValueError):
        get(data[:-1], 0)


def test_archive_equivalence():
    title = "Günter"
    line = "A quoted city and a second مدينة"
    values = [()] * len(ROLES)
    values[3] = ((2, 8), (10, 13))
    values[-1] = ((0, 1), (len(line) - 3, len(line)))
    doc = pack([(title, line)], [record(values)])
    for wide in (False, True):
        b = Index.load(doc, wide)
        assert len(b.rows) == 1
        for role, positions in zip(ROLES, values, strict=True):
            text, points = b.answer(title, line, role)
            assert points == positions
            assert text == " ".join(line[a:c] for a, c in positions)
        with pytest.raises(KeyError):
            b.answer(title, line + "x", ROLES[1])
    with pytest.raises(ValueError):
        Index.load(doc[:-1])
    with pytest.raises(ValueError):
        Index.load(pack([(title, line)]))
    with pytest.raises(ValueError):
        Index.load(pack([(title, line)] * 2, [record(values)] * 2))


def test_unreadable():
    for payload in (
        b"",
        b"\x7f",
        b"\x00" * 5,
        b"\x80" * 4,
        b"\x01\x00\x00\x00\x00",
        b"\x01\x00\x00\x00\x01\x00\x04",
    ):
        with pytest.raises(ValueError):
            unpack(payload, 3)
    with pytest.raises(ValueError):
        get(b"\x80\x00", 0)
    with pytest.raises(ValueError):
        put(bytearray(), -1)
    with pytest.raises(ValueError):
        record([()] * (len(ROLES) - 1) + [((0, 4), (1, 4))])
