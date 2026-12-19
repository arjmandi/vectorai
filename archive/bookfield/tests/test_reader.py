import hashlib
import json

import numpy as np
import pytest
import torch
import zstandard as zstd
from tokenizers import Tokenizer

from experiments.common import BOOKS, DATA, OUT, RESULTS, labels, metrics, read, supports
from experiments.judge_fields import parse
from experiments.qa_score import score
from experiments.summaries import event_ids
from src.memory import SPANS, coefficients, get_level, unit
from src.reader import Reader
from src.scale import ordered_symbols
from src.tokenflow import lexical_read
from src.values import load_values

torch.set_num_threads(3)


def test_text_hashes():
    manifest = json.loads((DATA / "sources.json").read_text())
    for name, row in manifest["books"].items():
        source = (DATA / (name + ".json")).read_bytes()
        assert hashlib.sha256(source).hexdigest() == row["text_sha256"]
        assert len(json.loads(source)) == row["chapters"]


@pytest.mark.parametrize("book", BOOKS)
def test_all_token_ids(book):
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    # The raw tokenizer snapshot defaults to fixed-length training inputs.
    tok.no_truncation()
    tok.no_padding()
    chapters = json.loads((DATA / f"{book}.json").read_text())
    truth = tok.encode(
        " ".join(t for c in chapters for t in c["paragraphs"]), add_special_tokens=False
    ).ids
    ids, offset = lexical_read(book)
    assert np.array_equal(ids, truth)
    assert len(offset) == len(get_level(book).code) + 1
    assert (np.diff(offset) <= 96).all()
    exact, bound = load_values(book)
    assert np.array_equal(ids, exact)
    assert np.array_equal(bound, offset)
    with np.load(OUT / f"{book}-rawzstd.npz") as data:
        raw = np.frombuffer(zstd.ZstdDecompressor().decompress(data["compressed"].tobytes()), "<u2")
        assert np.array_equal(raw, exact)
    assert len(np.unique(np.load(OUT / "lexicon.npy"))) == 30522


@pytest.mark.parametrize("book", BOOKS)
def test_code_coverage(book):
    full = get_level(book)
    for span in SPANS:
        mem = get_level(book, span)
        assert np.all(mem.anchors >= mem.first) and np.all(mem.anchors < mem.end)
        assert np.array_equal(mem.end[:-1], mem.first[1:])
        assert mem.first[0] == 0 and mem.end[-1] == len(full.code)
        assert np.all(mem.chapter == full.chapter[mem.anchors])
        assert np.all(mem.chapter[mem.edges[:, 1]] == mem.chapter)
        assert np.all(mem.chapter[mem.edges[:, 2]] == mem.chapter)
        assert np.all(mem.edges < len(mem.code))
        assert np.allclose(np.linalg.norm(unit(coefficients(mem.code)), axis=1), 1.0)


@pytest.mark.parametrize("book", BOOKS)
def test_rankings_and_readback(book):
    q = np.load(OUT / f"{book}-queries.npy")
    reader = Reader(book, "lexical")
    base = json.loads((RESULTS / "questions.json").read_text())[book]
    m, z = reader.score(q)
    order = m.anchors[np.argsort(-z, axis=1, kind="stable")]
    assert np.array_equal(order[:, :3], [row["top"] for row in base])
    assert len(q) == len(labels(book)) == 36
    for name, key in [
        ("diffusion", "diffusion"),
        ("gradient_exact", "gradient_exact"),
        ("weighted", "weighted"),
        ("projected", "projected"),
    ]:
        m, z = reader.score(q, method=name)
        out = m.anchors[np.argsort(-z, axis=1, kind="stable")]
        perf = next(
            r
            for r in read("retrieval")
            if r["span"] == "1" and r["book"] == book and r["model"] == key
        )
        assert metrics(out, supports(book))["hit3"] == int(perf["hit3"])
    _, weights = reader.score(q, method="attention")
    assert np.allclose(weights.sum(1), 1.0)
    assert all(r["chapter"] > 0 for r in reader.read(None, span=16, k=4, stratified=True))
    with pytest.raises(ValueError):
        reader.decode([-1])
    with pytest.raises(ValueError):
        Reader(book, "lexical", 1)


def test_meaning_reversal():
    preserved = Reader("oz", "lexical").decode([44])[0]["text"]
    latent = Reader("oz", "latent").decode([44])[0]["text"]
    assert "no, i cannot do that" in preserved
    assert "i can do that" in latent


@pytest.mark.parametrize("book", BOOKS)
def test_nested_timeline(book):
    bands = np.load(OUT / f"{book}-bands.npy")
    prev = set()
    expected = [r for r in read("scale") if r["book"] == book and r["ordering"] == "language"]
    for j in (0, 1, 2, 6):
        intervals = 2**j
        subset, offset, ids = ordered_symbols(book, bands, intervals)
        assert np.array_equal(subset, np.flatnonzero(bands <= j))
        assert set(subset) >= prev
        prev = set(subset)
        assert int(expected[j]["events"]) == len(event_ids(subset, labels(book, "events")))
        assert offset[-1] == len(ids) == int(expected[j]["tokens"])
        if j == 6:
            assert np.array_equal(ids, load_values(book)[0])


def test_metrics_are_declared():
    assert score("The Queen!", "queen") == (1, 1.0)
    assert score("UNKNOWN", "Alice") == (0, 0.0)
    assert parse("[0,1]", 2).tolist() == [0, 1]
    assert parse("[0,1]", 3) is None
    assert parse("[NaN,0]", 2) is None
    assert len(read("qa_detail")) == 432
    assert len(read("field_details")) == 48 * 6
    assert (
        sum(
            int(r["entries"])
            for r in read("stress")
            if r["method"] == "ddim" and r["nodes"] == "65537"
        )
        == 2507969916
    )


@pytest.mark.parametrize("book", BOOKS)
def test_global_response_reader(book):
    from src.response import Response

    op = Response(book)
    x = np.random.default_rng(128).normal(size=(9, 384)) * 0.3
    y = op(x)
    fast = op(x, method="softmax")
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.linalg.norm(y - fast) / np.linalg.norm(fast) < 0.08
    assert len(op.search(y, "lexical", 2)) == 2
    with pytest.raises(ValueError):
        op(x[:, :32])
    with pytest.raises(ValueError):
        op(x * np.nan)


def test_full_reference_counts():
    rec = [r for r in read("all_results") if r["group"] == "novel"]
    assert sum(int(x["pairs"]) for x in rec) == 44_022_360_924
    assert {x["book"] for x in rec} == set(BOOKS)
    for r in rec:
        assert int(r["bytes"]) == (OUT / (r["book"] + "-responses.npz")).stat().st_size
        assert float(r["fitted"]) < float(r["field"]) < 0.03
    assert len(read("narrative")) == 24
