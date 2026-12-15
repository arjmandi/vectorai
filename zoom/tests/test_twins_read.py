import numpy as np
import pytest
import torch

from src.shelves_grade import NAMES
from src.twins_data import prompted
from src.twins_model import Flow
from src.twins_read import READERS, Writer, batches, check_codes, evaluate, have_units
from src.twins_score import CONTRASTS, paired
from src.vertex_atlas import V
from src.vertex_data import D
from src.vertex_score import task_position


@pytest.fixture(scope="module")
def lexical():
    rng = np.random.default_rng(42)
    return tuple(rng.standard_normal((V, D), dtype=np.float32).astype("e") for _ in range(2))


def examples():
    segments = (
        [101, 2, 102],
        [101, 2, 5, 6, 8, 102],
        [101, 2, 4, 102],
        [101, 2, 3, 5, 8, 7, 102],
        [101, 2, 12, 12, 102],
    )
    p = np.r_[0, np.cumsum([len(x) for x in segments])]
    return np.concatenate(segments).astype("<u2"), p


def test_static_has_no_hidden_inputs(lexical):
    model = Writer("static", lexical)
    z, p = examples()
    t = prompted([[101, 6, 102], [101, 12, 102]])
    q = model.ask(t)
    v = model.book(z, p, 10)
    a = lexical[0][t].astype("f")
    b = lexical[1][z].astype("f")
    np.testing.assert_allclose(q, a / np.linalg.norm(a, axis=-1, keepdims=True), atol=1e-6)
    np.testing.assert_allclose(v, b / np.linalg.norm(b, axis=-1, keepdims=True), atol=0.0003)
    ans = evaluate(q, v, p)
    brute = np.stack(
        [(q @ v[i:j].astype("f").T).max(-1).mean(-1) for i, j in zip(p[:-1], p[1:], strict=True)],
        axis=1,
    )
    np.testing.assert_allclose(ans.value, brute, atol=1e-7)
    assert ans.probes == 2 * 32 * len(v)
    with pytest.raises(ValueError):
        evaluate(q, v.astype("f"), p)


def test_masked_batch_agrees_with_singletons(lexical):
    def loader(mode, document):
        return Flow(document).eval()

    torch.manual_seed(4)
    model = Writer("faces", lexical, loader)
    z, p = examples()
    v = model.book(z, p, 1024)
    np.testing.assert_allclose(v, model.book(z, p, 9), atol=0.0003)
    for i, j in zip(p[:-1], p[1:], strict=True):
        new = model.book(z[i:j], np.array([0, j - i]))
        np.testing.assert_allclose(v[i:j], new, atol=0.0003)
    t = prompted([[101, 102], [101, 1, 5, 103, 2, 102]])
    np.testing.assert_allclose(
        model.ask(t), np.concatenate([model.ask(x[None, :]) for x in t]), atol=1e-6
    )


@pytest.mark.parametrize("cap", [7, 11, 32, 4096])
def test_buckets(cap):
    z, p = examples()
    lengths = np.diff(p)
    u = list(batches(lengths, cap))
    assert np.array_equal(np.sort(np.concatenate(u)), np.arange(len(lengths)))
    assert all(len(k) * lengths[k].max() <= cap for k in u)
    np.testing.assert_array_equal(check_codes(z, p), p)


@pytest.mark.parametrize("i,code", [(0, 3), (2, 3), (1, 4), (6, 61022)])
def test_bad_stream(i, code):
    z, p = examples()
    z[i] = code
    with pytest.raises(ValueError):
        check_codes(z, p)


def test_bad_dimensions(lexical):
    with pytest.raises(ValueError):
        Writer("unknown", lexical)
    with pytest.raises(ValueError):
        list(batches(np.array([1, 20]), 32))
    with pytest.raises(ValueError):
        list(batches(np.array([6, 20]), 12))
    with pytest.raises(ArithmeticError):
        have_units(np.full((3, D), np.nan), 0.02)


@pytest.mark.parametrize("unit", ["title", "question"])
def test_objective_intervals(unit):
    labels = np.array([35, 35, 37, 39])
    scores = {}
    for key in READERS:
        x = np.ones((4, len(NAMES) + 1))
        if key.startswith("faces_"):
            x[:, 0] = 0.25
            x[2, task_position("complete8")] = 0
        scores[key] = x
    assert len(set(CONTRASTS)) == 18
    for drop in (False, True):
        table = paired(labels, scores, unit, drop, draws=64)
        assert len(table) == 18
        for row in table:
            assert row["works"] == 2
            assert row["requests"] == 4 - int(drop)
            if row["metric"] == "error":
                assert row["estimate"] == row["upper"] == row["lower"] == -0.5
            elif row["metric"] == "complete8":
                diff = -1 / 6 if unit == "title" else -0.25
                assert row["estimate"] == pytest.approx(0 if drop else diff)
            else:
                assert row["estimate"] == row["upper"] == row["lower"] == 0
