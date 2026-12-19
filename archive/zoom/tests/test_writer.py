"""Portable document format, exact source addresses, and live branch accounting."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.mrqa import windows
from experiments.roles import controls
from src.data import ROOT
from src.index import BM
from src.index import pack as vectors
from src.index import unpack as decode_vectors
from src.library import Reader, serialize
from src.progressive import compile_text, pack, read, unpack
from src.read import decode
from src.relations import compile_rules
from src.relations import read as lookup


def test_progressive_source_and_thresholds():
    s = " \r\n" + (ROOT / "examples" / "route.txt").read_text() + "\r\n📖"
    obj = unpack(pack(compile_text(s, "An evening collection point for library books")))
    prev = set()
    for tier, cap in enumerate((48, 112, 224)):
        out = read(obj, tier)
        spans = {tuple(t) for t in out["spans"]}
        assert prev <= spans
        assert out["words"] <= cap and len(spans) > 0
        assert out["text"] == " ".join(s[a:b] for a, b in sorted(spans))
        for mode in ("direct", "reference", "learned", "samples"):
            assert out["spans"] == read(obj, tier, mode, mesh=2)["spans"]
        prev = spans
    final = read(obj, 3)
    assert final["text"].encode() == s.encode()
    assert final["digest"] == hashlib.sha256(s.encode()).hexdigest()
    for time in (0.0, 0.05, 0.47, 1.0, 2.0, 11.0, 65.0, 1e8):
        assert read(obj, at=time)["spans"] == read(obj, at=time, mode="reference")["spans"]
    with pytest.raises(ValueError):
        read(obj, at=1.0, mode="direct")
    with pytest.raises(ValueError):
        read(obj, mesh=1)
    with pytest.raises(ValueError):
        unpack(b"wrong")
    with pytest.raises(ValueError):
        unpack(pack({**obj, "text": s + "x"}))
    with pytest.raises(ValueError):
        unpack(pack({**obj, "ends": obj["ends"][1:]}))
    with pytest.raises(ValueError):
        compile_text("", "")


def test_large_source_is_usable():
    # 700 independent sentences force a multi-round writer.
    text = " ".join(f"In trial {j} the library recorded {j + 12} visits." for j in range(700))
    rec = compile_text(text, "Visit history")
    assert rec["rounds"] > 1
    assert len(rec["starts"]) == 700
    assert read(rec, 3)["text"] == text
    assert 0 < read(rec, 2)["words"] <= 224


def test_lex_scores_and_codes():
    x = np.arange(-7.0, 9.0)[:14].reshape(1, -1)
    assert np.allclose(decode_vectors(vectors(x)), x / np.linalg.norm(x))
    assert np.all(decode_vectors(vectors(np.zeros((4, 4)))) == 0)
    with pytest.raises(ValueError):
        vectors(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        vectors(np.array([[np.inf, 0]]))
    bm = BM(["a b a c", "B", "Möbel a", "تجربة"])
    for q in ["a a", "a b c d", "MÖBEL", "B", "تجربة", "*"]:
        assert np.allclose(bm.score([q])[0], bm.single(q))


class Fake:
    def embed(self, texts, **kwargs):
        return np.tile(np.array([[0.25, 0.25, 0.5, 0.75]], dtype="f"), (len(texts), 1))


class Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, pairs, batch):
        self.n += len(pairs)
        return np.array(
            [[0, 1, (50 if q == "high" else -6), 0, 1, 1, 12, 0] for q, doc in pairs], dtype="f"
        )


def test_many_policies_charge_only_observed_passages(tmp_path):
    body = [f"{i} Straße numéro {i}." for i in range(12)]
    fake = Fake()
    path = tmp_path / "example.vzm"
    with pytest.raises(ValueError):
        serialize([], fake, path)
    serialize(body, fake, path)
    model = Counter()
    r = Reader(path, fake, model)
    assert r.read([]) == []
    for name in [
        "fast",
        "quality",
        "balanced",
        "two-1.7",
        "dual-1.5",
        "gap-2.5",
        "protect",
        "calibrated",
        "fixed1",
        "fixed4",
        "fixed8",
        "all-balanced",
        "all-two-1.7",
    ]:
        model.n = 0
        items = r.read(["high", "low"], name)
        assert sum(a.reads for a in items) == model.n
        for a in items:
            assert a.answer == body[a.passage][a.start : a.end]
            assert a.tokens == a.reads * 12
            assert a.upper_gap is None or a.upper_gap >= 0
        if name.startswith("fixed"):
            assert model.n == 2 * int(name[5:])
        if name in ("balanced", "two-1.7"):
            full = r.read(["high", "low"], "all-" + name)
            fast = r.read(["high", "low"], name, schedule=(1, 2, 4, 8))
            assert (
                [v.passage for v in items] == [v.passage for v in full] == [v.passage for v in fast]
            )
            assert items[0].reads == 1
    abstain, accept = r.read(["low", "high"], "two-1.7", minimum_score=8.75)
    assert abstain.abstained and abstain.answer == "" and abstain.start == abstain.end == 0
    assert not accept.abstained and accept.answer
    with pytest.raises(ValueError):
        r.read(["q"], "balanced", (1, 2, 2, 8))
    with pytest.raises(ValueError):
        r.read([" "])
    with pytest.raises(ValueError):
        r.read(["q"], "fixed0")
    with pytest.raises(ValueError):
        r.read(["q"], minimum_score=float("nan"))
    serialize(body, None, path, "bm")
    r = Reader(path, None, model)
    assert r.read(["numéro 2"], "fixed8")[0].reads == 8
    with pytest.raises(ValueError):
        r.read(["numéro 2"], "balanced")


@pytest.mark.parametrize("n", range(1, 9))
def test_tiny_indexes(n, tmp_path):
    p = tmp_path / "x"
    serialize(["One passage in a book."] * n, Fake(), p)
    r = Reader(p, Fake(), Counter())
    for method in ["balanced", "dual-1.5", "gap-1.7", "two-1.7", "fixed8", "protect"]:
        ans = r.read(["question"], method)[0]
        assert 1 <= ans.reads <= n and 0 <= ans.passage < n


def test_legal_spans_only():
    text = "a  b c"
    enc = SimpleNamespace(
        sequence_ids=[None, 0, None, 1, 1, 1, None],
        offsets=[(0, 0)] * 3 + [(0, 1), (1, 4), (5, 6), (0, 0)],
    )
    pred = np.array([[0.0, 0.0], [99.0, 99.0], [0, 0], [6, 0], [5, 4], [0, 7], [0, 0]])
    a, b, *_ = decode(pred, enc, text, 2)
    assert text[a:b] == "b c"
    assert decode(pred, enc, text, 3)[:2] == [0, 6]
    assert decode(pred, SimpleNamespace(sequence_ids=[0]), text)[:2] == [0, 0]


def test_scope_and_conflicts():
    assert len(controls()) == 1920
    facts = compile_rules("Lina gave her new bicycle to Zed at the station.")
    assert lookup(facts, "Who got the bicycle at the station?").value == "Zed"
    assert lookup(facts, "Who got the bicycle?") is None
    assert compile_rules("Someone gave something to someone else.") is None
    a = "Lina gave the bicycle to Zed at the station."
    assert (
        lookup(
            compile_rules(a + " " + a.replace("Zed", "Mira")), "Who got the bicycle at the station?"
        )
        is None
    )
    assert (
        lookup(compile_rules(a + " But this was a lie."), "Who got the bicycle at the station?")
        is None
    )


def test_mrqa_windows_cover_text():
    text = " ".join(str(i) for i in range(520))
    spans = list(windows(text))
    assert len(spans) == 3 and spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(len(text[a:b].split()) <= 224 for a, b in spans)
    assert list(windows("")) == []
