import numpy as np
import pytest

from src.guten import Shelf
from src.guten_service import DYNAMIC, READERS, Components, Index, compare, serve, signature
from src.guten_session import ALL
from tests.test_guten_encoder import Tiny
from tests.test_guten_joint import Model as Neural
from tests.test_guten_session import Model


class Question(Tiny):
    def __init__(self):
        self.counter = 0

    def ids(self, texts):
        self.counter += len(texts)
        return [[42, 31, len(t) + 1] for t in texts]

    def __call__(self, x, types):
        return np.tile(super().__call__(x, types), (1, 1, 128))


def book():
    rng = np.random.default_rng(42)
    passages = [" ".join([f"find{j} is in the yard."] * 24) for j in range(25)]
    shelf = Shelf.build(passages)
    emb = {
        k: rng.normal(size=(size, 384)).astype("f2")
        for k, size in (("child", len(shelf.lo)), ("passage", len(passages)))
    }
    return passages, emb


def test_reject_request_cache():
    t, v = book()
    with pytest.raises(ValueError):
        Index.open(t, {**v, "question": v["child"]})


def test_live():
    index = Index.open(*book())
    query = Question()
    c = Components(query, Neural("reader"), Model(), 2)
    questions = ["Where is find4?", "Tell me why."]
    replies = {k: serve(k, c, index, questions) for k in READERS}
    assert query.counter == len(questions) * len(READERS)
    for k in DYNAMIC:
        assert replies[k].stats["output"] == replies[ALL].stats["output"]
        assert replies[k].stats["tokens"] <= replies[ALL].stats["tokens"]
    for row in compare(replies):
        assert row["different"] == row["scores"] == row["displays"] == 0
    assert replies["initial"].stats["calls"] == 0
    assert replies["prior6"].stats["pairs"] == 12
    assert replies["read32"].stats["tokens"] == replies[ALL].stats["tokens"]
    assert sum(index.size().values()) > 0


def test_signature_includes_locations():
    assert signature([[[[2, 4, 10, b"test"]]]]) != signature([[[[2, 5, 11, b"test"]]]])
