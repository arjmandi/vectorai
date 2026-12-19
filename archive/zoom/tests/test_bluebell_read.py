import numpy as np
import pytest

from src.bluebell import ANSWERS
from src.bluebell_read import Pack, verify
from src.lilac import Input


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens

        class Piece:
            ids = [ord(c) + 9 for c in text] if text not in ANSWERS else [ANSWERS.index(text) + 42]

        return Piece()


def test_only_deduplicate_within_a_question():
    ex = Input("Joe hardly saw Mary.", "Did Joe see Mary often?")
    t = Tokenizer()
    p = Pack.make(t, [ex, ex])
    assert len(p.ids) == 4 and p.lookup.tolist() == [[0, 1, 1, 1], [2, 3, 3, 3]]
    assert p.sizes.tolist() == [[0, 4, 4, 4], [0, 4, 4, 4]]
    assert p.sha != Pack.make(t, [ex]).sha
    d = dict(
        logp=np.zeros((4, 7, 3, 2)),
        internal=np.zeros((4, 7, 8, 5, 3)),
        features=np.zeros((4, 7, 512)),
        words=p.sizes,
        lookup=p.lookup,
    )
    with pytest.raises(ValueError):
        verify(p, d)
    d["logp"][:, 4:, 2] = np.nan
    verify(p, d)
    d["internal"][0, 0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        verify(p, d)
