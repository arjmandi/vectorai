from types import SimpleNamespace

import numpy as np
import pytest

from src.xp_data import Request, fingerprint, key
from src.xp_tokens import Lines, chunk, layout, make, normalize, probes, question_ids


class Direct:
    cls_token_id = 0
    pad_token_id = 1
    sep_token_id = 2

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) + 9 for c in text if not c.isspace()]


class Word(Direct):
    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=super().encode(text, add_special_tokens))


def test_normalized_question_with_apos_and_non_ascii():
    assert normalize("  Can'T -- M./x ü?") == "cant mx ü"
    assert normalize("NO… _well_") == "no… well"
    assert question_ids("How?", Word()) == [0, 113, 120, 128, 2]
    with pytest.raises(ValueError):
        question_ids("?!", Word())


def test_complete_sentences_sent_to_the_next_block_when_one_over_budget():
    text = "abc   de "
    splits = [(0, 5), (5, 9)]
    assert chunk(text, splits[0], 0) == ("abc", 0, 3)
    assert chunk(text, splits[1], 1) == (" de", 6, 8)
    q = question_ids("X", Word())
    at = list(layout(q, text, splits, Word(), 9))
    over = list(layout(q, text, splits, Word(), 8))
    assert len(at) == 1 and len(over) == 2 and len(at[0][0]) == 9
    assert at[0][1] == [(0, 3, 3, 6), (6, 8, 6, 8)]
    assert over[1][1] == [(6, 8, 3, 5)]
    assert over[0][0][:-1] + over[1][0][3:] == at[0][0]
    with pytest.raises(ValueError):
        list(layout(q, text, splits, Word(), 6))


def test_private_panel_reopens_independently_and_rejects_bad_endpoints():
    text = "  abc!  No."
    docs = [Request("Now?", (text,), (0,), -1), Request("Why?", (text,), (0,), -1)]
    mapping = {key(text): [(0, 2), (2, 6), (7, 11)]}
    assert fingerprint(docs) != fingerprint(docs[::-1])
    rows, lost = make(docs, mapping, Word())
    assert rows.n == len(docs) and lost == 0 and rows.spans.shape == (4, 4)
    assert probes(docs, mapping, rows, Direct()) == (2, 2)
    assert np.array_equal(rows.entry(0)[1], rows.entry(1)[1])
    bad = rows.spans.copy()
    bad[1, 2] -= 1
    with pytest.raises(ValueError):
        Lines(**{**vars(rows), "spans": bad}).verify()


def test_single_supplied_passage_and_five_distinct_book_addresses():
    assert Request("q", ("a",) * 5, (0, 1, 2, 3, 4), 2).book == 2
    with pytest.raises(ValueError):
        Request("q", ("a",) * 5, (0, 1, 2, 3, 2), 1)
    with pytest.raises(ValueError):
        Request("q", ("a", "b"), (0, 1), -1)
