import json

import numpy as np
import pytest

from experiments.potential_eval import utility
from src.book import Edition, paragraphs, write
from src.data import ROOT
from src.planner import Planner
from src.progressive import compile_text, read
from src.segmentation import sentences


class Encoder:
    def __init__(self):
        self.opened = []

    def embed(self, texts, query=False, **options):
        if not query:
            self.opened.extend(texts)
        return np.tile(np.array([[0.25, 0.25, 0.5, 0.75]], "f"), (len(texts), 1))


class Span:
    def __call__(self, pairs, batch):
        return np.array([[0, 3, 33, 0, 1, 1, 5, 0] for _, text in pairs], "f")


@pytest.mark.parametrize(
    "s",
    [
        " \r\n\r\nA B C.\r\n\r\nNext.\n\n",
        "a\n\n\n  b c\n",
        "é🥐\nA\tB. ",
        "   long   word   cuts here",
    ],
)
def test_split_is_reversible(s):
    v = paragraphs(s, 2)
    assert "".join(v) == s and all(0 < len(x.split()) <= 2 for x in v)
    with pytest.raises(ValueError):
        paragraphs("   \n")
    with pytest.raises(ValueError):
        paragraphs(s, 0)


def test_one_passage_update_and_stale_reference(tmp_path):
    enc = Encoder()
    a = "Zed received a new bicycle at the station.\r\n\r\n"
    b = "Fox carried the little red basket home."
    d1 = tmp_path / "v1.vzb"
    d2 = tmp_path / "v2.vzb"
    info = write(d1, [a, b], "Delivery log", enc, version="one")
    assert info["encoded"] == 2
    doc = Edition(d1)
    with pytest.raises(ValueError):
        doc.attach(enc, Span(), version="two")
    doc.attach(enc, Span(), version="one")
    res = doc.ask(["Who got the bicycle?"])[0]
    c = res["citation"]
    assert doc.verify(c) and c["quote"] == res["answer"] and doc.text() == a + b
    assert doc.zoom(3)["text"] == a + b and doc.zoom(0)["edition"] == doc.id
    for v in [
        None,
        {},
        dict(c, quote="fake"),
        dict(c, passage=-1),
        dict(c, start=True),
        dict(c, end=77),
    ]:
        assert not doc.verify(v)
    info2 = write(d2, [a.replace("Zed", "Lou"), b], "Delivery log", enc, previous=d1, version="one")
    assert info2["encoded"] == info2["reused"] == 1 and len(enc.opened) == 3
    assert not Edition(d2).verify(c)
    assert "Zed" not in Edition(d2).text()
    assert doc.verify(c)
    assert Edition(d2).zoom(3)["text"] == (a + b).replace("Zed", "Lou")
    d3 = tmp_path / "v3.vzb"
    altered = write(d3, [a, b], "Delivery log", enc, previous=d1, version="two")
    assert altered["encoded"] == 2 and altered["reused"] == 0
    with pytest.raises(FileExistsError):
        write(d1, [a], "New", enc)
    assert doc.ask(["Who?"], minimum_score=99.0)[0]["citation"] is None


def test_repeated_documents_and_reordering(tmp_path):
    enc = Encoder()
    docs = ["This is an important fact. ", "This is a less important point. "] * 2
    info = write(tmp_path / "a", docs, "First record", enc, version="alpha", writer="joint")
    assert info["encoded"] == len(set(docs))
    meta = write(
        tmp_path / "b", docs[::-1], "New order", enc, version="alpha", previous=tmp_path / "a"
    )
    assert meta["reused"] == len(docs) and meta["encoded"] == 0
    assert Edition(tmp_path / "b").text() == "".join(docs[::-1])


def test_portable_planner_matches_research_decoder():
    m = Planner()
    s = (ROOT / "examples/route.txt").read_text()
    title = "An evening collection point for library books"
    state = compile_text(s, title, m, writer="potential")
    units = sentences(s)
    g, f = m.model.compile([v[0] for v in units], title)
    net, base = m.model.estimate(g, f)
    cfg = json.loads((ROOT / "output/views.json").read_text())["nested"]
    paths = g.read(g.choose(utility(net, base, **cfg)))
    for i, ids in enumerate(paths):
        assert read(state, i, mode="direct")["text"] == " ".join(units[j][0] for j in ids)
        assert (
            read(state, i, mode="learned", mesh=2)["text"]
            == read(state, i, mode="certified")["text"]
        )
