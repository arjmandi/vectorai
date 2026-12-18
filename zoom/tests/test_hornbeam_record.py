from types import SimpleNamespace

import numpy as np
import pytest

from src.hornbeam import DEPTHS, METHODS, RATES
from src.hornbeam_record import BEFORE, CONTROLS, MENU, controls, inputs
from src.rowan_data import Stream


def test_seven_interventions_share_the_same_original_sparse_answers():
    z = {"answer": np.arange(len(BEFORE) * 2 * 32 * 6).reshape(len(BEFORE), 2, 32, 6)}
    assert len(MENU) == len(set(MENU)) == len(DEPTHS) * len(RATES) * len(METHODS) == 70
    for rate in RATES:
        assert ("heat", rate, "both") in CONTROLS
        block = controls(z, rate)
        assert np.array_equal(block, z["answer"][BEFORE.index(("heat", rate, "both")), 1])
        assert not np.array_equal(block, z["answer"][BEFORE.index(("heat", rate, "both")), 0])


def test_uncached_collection_includes_unused_documents_and_no_address_permutation():
    n = 2048
    stream = Stream(np.arange(12), np.array([0, 5, 9, 12]), np.zeros((12, 2)))
    ask = np.arange(n) // 2
    addr = np.tile([2, 0], n // 2)
    d = SimpleNamespace(passage=stream, ask=ask, addr=addr)
    book = SimpleNamespace(data=d)
    prior = dict(ask=ask, addr=addr)
    _, docs, start, length = inputs("check", book, prior)
    assert docs is stream and (start[::2] == 9).all() and (length[1::2] == 5).all()
    pilot = dict(ask=ask[:32], addr=addr[:32])
    _, docs, start, length = inputs("pilot", book, pilot)
    assert len(docs.ids) == 8 and (start[::2] == 5).all() and (length[1::2] == 5).all()
    for bad in (dict(ask=ask, addr=addr[::-1]), dict(ask=ask[::-1], addr=addr), pilot):
        with pytest.raises(ValueError):
            inputs("check", book, bad)
