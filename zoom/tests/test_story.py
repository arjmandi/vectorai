import numpy as np
import pytest

from experiments.outline_eval import fit_paths, forecast
from src.contexts import deposit, directions, diverse, interleave, interpolate
from src.data import OUT, ROOT
from src.paragraphs import blocks
from src.progressive import compile_text, pack, read, unpack
from src.story import Story, combine


def test_forecast_writing():
    rng = np.random.default_rng(814)
    v, old, x = [[rng.normal(size=m) for m in (1, 18, 16)] for j in range(3)]
    for cfg in ({}, dict(amount=0.2, mix=0.8, scale=0.55, weight=(0.5, 1, 2))):
        for a, b in zip(combine(v, old, x, **cfg), forecast(v, old, x, **cfg), strict=True):
            np.testing.assert_allclose(a, b)


def test_read_finished_example_without_any_fitted_writers():
    article = (ROOT / "examples/route.txt").read_text()
    writing = unpack((OUT / "reading.vz").read_bytes())
    assert writing["text"] == article
    assert writing["writer"] == "outline"
    seen = set()
    for j in range(3):
        strict = read(writing, j)
        for tag in ("direct", "reference", "learned", "samples"):
            assert strict["text"] == read(writing, j, tag)["text"]
        active = read(writing, j, "fold")
        seen.update(tuple(x) for x in active["spans"])
        past = read(writing, j, "history")
        assert seen == set(map(tuple, past["spans"]))
        assert past["words"] <= 224 and past["words"] == active["distinct_words"]
        assert past["text"] == " ".join(article[a:b] for a, b in sorted(seen))
    assert read(writing, 3)["text"] == article


@pytest.mark.skipif(
    not any(OUT.glob("outline-*.cbm")),
    reason="Optional fitted writer. See REPRODUCE.md through experiments.outline_fit.",
)
def test_underlying_policy_agrees_on_real_text():
    article = (ROOT / "examples/route.txt").read_text()
    title = "Library access project"
    texts = [v for v, _ in blocks(article)]
    s = Story()
    g, f, _ = s.model.compile(texts, title)
    v = s.model.estimate(g, f)
    old, x = s.model.original(g, f)
    ref, _ = fit_paths(g, f, v, old, x, s.params)
    writing = compile_text(article, title, model=s, writer="outline")
    assert unpack(pack(writing)) == writing
    assert (OUT / "reading.vz").read_bytes() == pack(writing)
    seen = set()
    for j in range(3):
        strict = read(writing, j)
        for tag in ("direct", "reference", "learned", "samples"):
            assert strict["text"] == read(writing, j, tag)["text"]
        active = read(writing, j, "fold")
        past = read(writing, j, "history")
        assert strict["text"] == " ".join(texts[i] for i in ref["strict"][j])
        assert active["text"] == " ".join(texts[i] for i in ref["fold"][j])
        seen.update(tuple(x) for x in active["spans"])
        assert seen == set(map(tuple, past["spans"]))
        assert past["words"] <= 224 and past["words"] == active["distinct_words"]
        assert past["text"] == " ".join(article[a:b] for a, b in sorted(seen))
    assert read(writing, 3)["text"] == article


def test_transport_is_directional_and_order_reversible():
    x = np.array([[0, 1.0, 0, 0, 0]])
    left = directions(x, np.zeros_like(x), 0.5)
    right = directions(np.zeros_like(x), x[:, ::-1], 0.5)
    np.testing.assert_allclose(left, [[0, 0.25, 0.125, 0.0625, 0.03125]])
    np.testing.assert_array_equal(left, right[:, ::-1])
    with pytest.raises(ValueError):
        directions(x, x, 1.0)
    with pytest.raises(ValueError):
        directions(x, x.T)


def test_window_coordinates():
    center, vals = interpolate(np.array([2, 4, 6, 7]), np.array([[0, 4, 6, 10.0]]))
    np.testing.assert_array_equal(vals, [[0, 2, 4, 5, 6, 10.0]])
    np.testing.assert_array_equal(center, np.arange(2, 8))
    ranked = diverse(center, vals, 2, 2)
    np.testing.assert_array_equal(ranked, [[7, 4]])
    with pytest.raises(ValueError):
        diverse(center, vals, 3, 2)
    h = deposit(np.array([[0, 1, 5, 8]]), np.array([[0, 0, 0, 1.0]]), 10)
    assert h.shape == (1, 6) and h.argmax() == 5 and (h >= 0).all()
    z = interleave(np.array([[1, 7, 10, 12]]), np.array([[1, 4, 9, 13]]), 4)
    np.testing.assert_array_equal(z, [[1, 7, 4, 10]])
