from itertools import combinations

import numpy as np
import pytest

from src.finish_contract import ALL, PRIMARY, assignments, build, tag, validate, work
from src.finish_excerpts import Page
from src.finish_market import expected, exposures, offers
from src.finish_segments import Paragraph
from src.review_value import law


@pytest.mark.parametrize("seed", range(80))
def test_exposing_one_detail_per_source(seed):
    g = np.random.default_rng(seed)
    n = 6
    p = np.tril(g.random((1, 5, 5)))
    p[0, 0, 0] = 0
    p /= p.sum()
    z = g.normal(size=(1, n))
    d = law(z, p, 0.8)
    ids = g.permutation(n)[: g.integers(1, n + 1)]
    eye = np.zeros((4, n))
    eye[:, ids] = g.random((4, len(ids)))
    r, a = expected(d, 0, ids, eye[:, ids])
    br = np.zeros((4, 2))
    for j in range(1, 5):
        for k in range(1, j + 1):
            rows = np.array(list(combinations(range(n), k)))
            w = np.exp(z[0, rows].sum(1) / 0.8)
            w = w / w.sum() * p[0, j, k]
            br[:, 0] += eye[:, rows].sum(2) @ w / j
            if j == k:
                br[:, 1] += eye[:, rows].prod(2) @ w
    np.testing.assert_allclose(r, br[:, 0], atol=1e-12)
    np.testing.assert_allclose(a, br[:, 1], atol=1e-12)
    assert np.min(r - a) >= -1e-12


def test_a_whole_source_is_different_from_a_high_probability_quotation():
    g = Paragraph.from_text("Ada spoke. Bob left. Later she returned.")
    p = Page((4,), [g], ((4,),), [np.array([2.0, -1.0, -5.0])], [None], [None])
    v = [p.entire(0), [np.array([True, False, True])], [np.zeros(3, bool)]]
    x = exposures(p, v, "length", 0.1)
    np.testing.assert_allclose(x[:, 0], [1, 0.9 * 5 / 7, 0])
    counts = np.zeros((1, 5, 5))
    counts[0, 1, 1] = 1
    d = law(np.ones((1, 4)), counts)
    policy = offers(p, v, d, 0, np.array([3]), dict(whole=0.1, kind="length", alpha=3))
    np.testing.assert_allclose(policy["intact"], [0.25, 0, 0])
    np.testing.assert_allclose(policy["together"], x[:, 0] / 4)
    np.testing.assert_allclose(policy["rooted"], x[:, 0])
    with pytest.raises(ValueError):
        exposures(p, [[np.array([1])]], "length", 0.1)
    with pytest.raises(ValueError):
        expected(d, 0, np.array([3]), np.array([[-0.1]]))


@pytest.mark.parametrize("seed", range(50))
def test_primary_copies_stay_independent(seed):
    g = np.random.default_rng(seed)
    messages = {k: str(g.integers(5)) for k in ALL}
    result = assignments(messages)
    for k in PRIMARY:
        assert result[k] == k
    for k in ALL:
        assert messages[k] == messages[result[k]]
        assert result[result[k]] == result[k]
    with pytest.raises(ValueError):
        assignments({k: messages[k] for k in PRIMARY})


@pytest.mark.parametrize(
    "detail",
    [
        {"slot": 1},
        {"role": "middle"},
        {"level": 1},
        {"prefill": 10},
        {"kept": 5},
        {"dropped": 10},
        {"offset": 10},
        {"first": 0.0},
        {"seconds": 1.1},
        {"text": 0},
        {"generated": 81},
        {"generated": 0},
        {"prepare": 0.4},
    ],
)
def test_request_validation(detail):
    text, digest = build("Library", "What happened?", "")
    assert len(digest) == 64
    r = work(20, {"lean": text}, {"lean": 400}, ["lean"])
    out = dict(
        slot=0,
        role="lean",
        level=0,
        prefill=400,
        tokens=400,
        kept=0,
        dropped=0,
        offset=0,
        seconds=0.5,
        first=0.3,
        prepare=0.1,
        generated=12,
        text="Unknown",
    )
    obs = dict(item=20, results=[out], seconds=1)
    validate(r, obs)
    out.update(detail)
    with pytest.raises(ValueError):
        validate(r, obs)


def test_illegal_text_length_or_request():
    with pytest.raises(ValueError):
        build("", "Q", "")
    with pytest.raises(ValueError):
        build("title", "Q", "<|im_end|>")
    with pytest.raises(ValueError):
        work(24, {"short": "q"}, {"short": 16385}, ["short"])
    with pytest.raises(ValueError):
        tag("pilot", "extra", 2)
    assert tag("test", "base", 10) == "finish-test-base-10"
