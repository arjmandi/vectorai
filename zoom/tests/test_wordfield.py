import os
import shutil

import numpy as np
import pytest

from experiments.wave_native import postings
from src.literary import Novel
from src.wordfield import Library, engine, prepare


@pytest.fixture(scope="module")
def machine():
    pytest.importorskip("pybind11")
    if not shutil.which(os.environ.get("CXX", "c++")):
        pytest.skip("Optional C++ compiler missing")
    return engine()


def test_index_equivalence(machine):
    text = [
        "He kept saying 'hello' and waving goodbye.",
        "Upon inspection the rose had wilted.",
        "Our queen resigned on Saturday.",
        "The bee smiled and turned slowly.",
        "He was waving goodbye to Eli.",
        "A town full of golden leaves.",
        "He mentioned the cities and a lady with a crown.",
        "Über der Straße blühen Bäume.",
    ]
    text += [f"Among the many topics of discussion was subject {k}." for k in range(310)]
    pairs = [
        ("They knew the queen resigned.", "The “rose” wilts."),
        ("The bees were “waving goodbye”", "a queen resigns in the cities"),
        ("crown cities with bees", "Saturday"),
        ("Über der Straße", "blühen Bäume"),
        ("", ""),
    ]
    ref = Novel(text)
    idx = Library({"volume": text}, machine)
    for pair in pairs:
        _, ptr, x, y = postings(ref, [pair])
        x0, p0, y0 = idx.table.impulses(prepare(*pair))
        np.testing.assert_array_equal(x0, x)
        np.testing.assert_array_equal(p0, ptr)
        np.testing.assert_allclose(np.asarray(y0).reshape(-1, 3), y, rtol=2.0e-6, atol=1.0e-10)
    r, a, s, t = idx.search(pairs, 8)
    for m in ["dense", "radius", "fallback"]:
        _, b, z, w = idx.search(pairs, 8, mode=m)
        assert np.array_equal(a, b)
        np.testing.assert_allclose(s, z, rtol=2.0e-10, atol=1.0e-10)
    for row in r:
        for x in row:
            assert x.quote == " ".join(text[x.first : x.stop]) and x.stop - x.first == 5


def test_no_flow_across_boundaries(machine):
    left = ["We stayed quiet."] * 7 + ["He was waving goodbye to Eli."]
    right = ["The silence fell."] * 35
    idx = Library({"one": left, "two": right}, machine)
    v, ids, scores, _ = idx.search([('"waving goodbye"', "He left")], 20, width=1)
    assert v[0][0].book == "one"
    assert np.all(scores[ids >= 8] == 0.0)
    with pytest.raises(ValueError):
        idx.search([("one", "two")], 15, width=7)


def test_multi_book_exact_pruning_and_boundary_ties(machine):
    rng = np.random.default_rng(8149)
    vocab = [
        "amber",
        "violet",
        "orange",
        "green",
        "azure",
        "black",
        "yellow",
        "silvery",
        "fuchsia",
        "gray",
        "ultraviolet",
        "cream",
    ]
    src = {}
    for i in range(10):
        src[str(i)] = [
            " ".join(rng.choice(vocab, rng.integers(3, 10))) + f" subject{i}."
            for _ in range(rng.integers(8, 132))
        ]
    src["another"] = ["The special topic here is amber violet and green."] * 15
    a = Library(src, machine)
    qs = [("“subject1”", "“subject1”"), ("", ""), ("amber green", "a special topic")] + [
        (" ".join(rng.choice(vocab, 15)), " ".join(rng.choice(vocab, 8))) for _ in range(128)
    ]
    with pytest.raises(ValueError):
        a.search(qs, mode="certified")
    a.table.write_bounds()
    assert a.table.extra_bytes > 0
    for k in [1, 3, 8]:
        _, x, z, run = a.search(qs, k, mode="adaptive")
        for mode in ["certified", "unpruned"]:
            _, y, v, other = a.search(qs, k, mode=mode)
            assert np.array_equal(x, y)
            assert np.allclose(z, v)
            assert not other[:, 3].sum()
            assert np.all(other[:, 0] <= run[:, 0])
            if mode == "certified":
                assert np.any(other[:, 2] < len(src))
    with pytest.raises(ValueError):
        a.table.write_bounds()


def test_distinct_library(machine):
    rng = np.random.default_rng(8155)
    vocab = [
        "amber",
        "violet",
        "orange",
        "green",
        "azure",
        "black",
        "yellow",
        "silvery",
        "fuchsia",
        "gray",
        "ultraviolet",
        "cream",
    ]
    src = {}
    for i in range(8):
        src[str(i)] = [
            " ".join(rng.choice(vocab, rng.integers(3, 10))) + f" subject{i}."
            for _ in range(rng.integers(8, 132))
        ]
    src["odd"] = ["A common word."] * 5
    a = Library(src, machine)
    qs = [("“subject1”", "“subject1”"), ("", ""), ("amber green", "a special topic")] + [
        (" ".join(rng.choice(vocab, 15)), " ".join(rng.choice(vocab, 8))) for _ in range(128)
    ]
    _, ref, expected, _ = a.search(qs, mode="full_dp")
    for mode in ["scan_dp", "radius_dp", "lazy_dp", "until_dp", "greedy_dp", "overlap"]:
        _, idx, scores, work = a.search(qs, mode=mode)
        if mode != "overlap":
            assert (np.diff(np.sort(idx, axis=1), axis=1) >= 5).all()
        if mode not in ("greedy_dp", "overlap"):
            np.testing.assert_array_equal(np.sort(idx, axis=1), np.sort(ref, axis=1))
            np.testing.assert_allclose(scores, expected, rtol=2.0e-12)
        if mode == "until_dp":
            assert work[1:, 2].min() < 64
    with pytest.raises(ValueError):
        a.search(qs, k=4, mode="full_dp")


def test_legal_centers_equal_global_ranking(machine):
    text = {
        "first": ["Rain and falling embers."] * 151 + ["There was no rain or smoke."] * 4,
        "second": ["All the ships sailed on."] * 102,
        "third": ["The shadows involved further doubts."] * 72,
    }
    index = Library(text, machine)
    q = [("", ""), ("“rain”", "“ships”"), ("The shadows", "no rain or smoke")]
    ids, z, w = index.table.peaks([prepare(*p) for p in q])
    lo = np.searchsorted(index.bounds[1:], ids, side="right")
    assert (ids >= index.bounds[lo] + 2).all() and (ids <= index.bounds[lo + 1] - 3).all()
    assert (np.diff(z, axis=1) <= 0).all()
    _, smaller, scores, _ = index.search(q, 8, mode="overlap")
    np.testing.assert_array_equal(ids[:, :8], smaller)
    np.testing.assert_allclose(z[:, :8], scores)


def test_peak_features(machine):
    text = {
        "first": ["Rain and falling embers."] * 151 + ["There was no rain or smoke."] * 4,
        "second": ["All the ships sailed on."] * 102,
        "third": ["The shadows involved further doubts."] * 72,
    }
    index = Library(text, machine)
    q = [("", ""), ("“rain”", "“ships”"), ("The shadows", "no rain or smoke")]
    y = [prepare(*v) for v in q]
    ids, z, w = index.table.peaks(y)
    p, u, g = index.table.describe(y)
    np.testing.assert_array_equal(ids, p)
    np.testing.assert_array_equal(w, g)
    np.testing.assert_allclose(z, u[:, :, 0], rtol=1.0e-6)
    f = u[:, :, 1:4] @ np.array([1.0, 0.5, 0.125])
    b = u[:, :, 4:7] @ np.array([1.0, 0.5, 0.125])
    value = f + b + f * b * 0.125 + u[:, :, 19:21].sum(2)
    np.testing.assert_allclose(z, value, rtol=1.0e-6, atol=1.0e-8)
