from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from experiments.spectrum_clock import request_loop
from src.spectrum_audit import DEPTHS, RULES, inspect
from src.spectrum_live import (
    BASIC,
    FIXED,
    MAIN,
    MENU,
    OLD,
    QUEUE,
    STATIC,
    WORKS,
    Reader,
    Reply,
    schedule,
    trial,
)
from src.spectrum_reader import CHEAP, CUT, DEPTH, FAMILIES, TARGET, top


class Scores:
    def __init__(self, x):
        self.x = x

    def read(self, s):
        return self.x[np.asarray(s, dtype=int)]


class FakeBook:
    def __init__(self, ids):
        self.index = np.arange(DEPTH)
        self.ids = ids
        self.tables = {"sse": None}
        self.field = SimpleNamespace(ask=lambda *args: True)
        self.charges = []

    def request(self, *args):
        return SimpleNamespace(ids=self.ids, sparse=self.index)

    def design(self, k, s, p, keys, *_):
        if keys is None:
            return self.index
        self.charges.append(keys.copy())
        return keys


def mock_reader(seed):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(DEPTH)
    book = FakeBook(ids)
    x = rng.normal(size=DEPTH)
    y = x + rng.normal(size=DEPTH) * rng.random()
    scores = {name: Scores(x if name == CHEAP else y) for name in FAMILIES}
    docs = ["A" * (1 + i % 19) for i in range(DEPTH)]

    def before(s, key):
        choices = tuple(range(CUT))
        data = tuple(docs[j].encode() for j in choices)
        return SimpleNamespace(
            ids=choices, text=data, elapsed=(4, 1, 1, 1, 1), charges=(0, 0, 32, sum(map(len, data)))
        )

    return Reader(book, docs, scores, SimpleNamespace(reply=before)), ids, x, y


@pytest.mark.parametrize("seed", range(19))
def test_no_extra_observations(seed):
    reader, ids, x, y = mock_reader(seed)
    p = np.lexsort((ids, -x))
    _, _, z = inspect(ids[p], x[p], y[p])
    with patch("src.spectrum_live.dense", return_value=None):
        for k in MENU:
            reader.book.charges = []
            s = "raw"
            answer = reader.reply(s, k, 0.0)
            answer.audit(reader.docs)
            if k in STATIC:
                ref = top(ids, x if k == CHEAP else y)
            elif k in OLD:
                ref = np.arange(CUT)
            elif k in BASIC:
                ref = ids[:CUT]
            else:
                stop = answer.charges[0]
                opened = np.concatenate(reader.book.charges)
                np.testing.assert_array_equal(opened, p[:stop])
                ref = top(ids[p[:stop]], y[p[:stop]])
                assert len(reader.book.charges) == answer.charges[2]
                if k in FIXED:
                    assert stop == DEPTHS[FIXED.index(k)]
                if k in QUEUE:
                    with_audit = reader.reply(s, k, None)
                    assert with_audit.calibration == z[RULES.index(k[6:])]
                    assert with_audit.charges[0] == DEPTH
                    np.testing.assert_array_equal(with_audit.keys, top(ids, y))
                if k in WORKS:
                    with pytest.raises(ValueError):
                        reader.reply(s, k, None)
            np.testing.assert_array_equal(ref, answer.keys)


def test_separate_paid_probe_calls():
    reader, ids, x, y = mock_reader(5)
    order = np.lexsort((ids, -x))
    with patch("src.spectrum_live.dense", return_value=None):
        before = reader.reply("one", MAIN, -np.inf)
        y[order[8:]] = np.nan
        hidden = reader.reply("one", MAIN, -np.inf)
        assert before.keys == hidden.keys and before.charges == hidden.charges
        assert before.charges[0] == CUT
        with pytest.raises(ValueError):
            reader.reply("one", MAIN, 1e30)


def test_shuffle_and_reversal():
    b = np.repeat(np.arange(16, 19), 80)
    draw, selected = trial(b)
    assert np.array_equal(np.unique(draw), np.flatnonzero(selected))
    calls = list(schedule(selected, len(MENU)))
    assert len(calls) == len(b) * 2 * len(MENU)
    assert len(set((r, i, j) for r, _, i, j, _ in calls)) == len(calls)
    for _, phase, i, _, _ in calls:
        assert phase == 1 - int(selected[i])
    for phase in (0, 1):
        a, b = [[(i, j) for r, h, i, j, _ in calls if r == v and h == phase] for v in (0, 1)]
        assert a == b[::-1]
    with pytest.raises(ValueError):
        list(schedule(np.array([1, 0]), 2))


def test_paid_audits_and_thresholds():
    readers = {k: mock_reader(k)[0] for k in (22, 23)}
    labels = [(k, str(j)) for k in readers for j in range(81)]
    with patch("src.spectrum_live.dense", return_value=None):
        a = request_loop(readers, labels, {key: 0.0 for key in WORKS})
        assert a["keys"].shape == (len(labels), len(MENU), CUT)
        k = MENU.index(MAIN)
        for i in np.flatnonzero(a["paid"]):
            assert (a["clocks"][:, i, k, 5] == DEPTH).all()
            assert np.array_equal(a["keys"][i, k], a["keys"][i, MENU.index(TARGET)])
        assert np.isnan(a["values"][~a["paid"]]).all()
        assert a["charge"].min() > 0


def test_bad_receipt():
    r = Reply(tuple(range(CUT)), (b"123",) * CUT, (4, 1, 1, 1, 1), (129, 128, 1, 3 * CUT))
    with pytest.raises(ValueError):
        r.audit(["123"] * CUT)
