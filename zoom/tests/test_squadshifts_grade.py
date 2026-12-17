from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.beacon_stats import draws
from src.conduit_bench import ALL
from src.conduit_policy import FREE
from src.menu_bound import SCALE, amount
from src.squadshifts_grade import codes_to_grades, decode, diagnostic, encode, validate, weights
from src.squadshifts_rules import INDEX, MAIN, QUOTED, RETURNED, layout
from src.verdict_grade import Answers
from src.yardstick_grade import totals


@pytest.mark.parametrize("sizes", [[1], [3, 15], [7, 4, 125], [48, 787, 1991]])
def test_match(sizes):
    d = weights(sizes, 267)
    assert d.dtype == np.uint8
    np.testing.assert_array_equal(d, draws(sizes, 267))


def test_small_group_dictionary():
    rng = np.random.default_rng(44)
    a = rng.integers(0, 200, (121, 6346)).astype(float) / 27
    data = encode(a)
    np.testing.assert_array_equal(decode(**data), a)
    np.testing.assert_array_equal(decode(**data, cols=np.array([11, 0, 96])), a[:, [11, 0, 96]])
    data["slots"][3, 2] = 65535
    with pytest.raises(ValueError):
        decode(**data)


def case(n=43):
    layout()
    rng = np.random.default_rng(471)
    i = np.arange(n)
    flags = rng.random((n, 4)) > 0.6
    flags[:, :2] = True
    truth = np.repeat(rng.random((n, 8)) > 0.8, 2, axis=1)
    book = Answers(
        i % 7,
        flags,
        rng.random((n, 16)),
        truth,
        np.zeros_like(truth),
        rng.integers(0, 8, n),
        np.ones((n, 8)),
    )
    codes = rng.integers(0, 16, (n, len(ALL)), dtype=np.uint8)
    codes[:, INDEX] = 2 * book.winner + 1
    j, lead = i % 8, (i + 3) % 8
    alt = {"main": book}
    for k in QUOTED:
        addr = lead if RETURNED[k].endswith("_locator") else j
        codes[:, ALL.index(k)] = 2 * addr
        if RETURNED[k] == "main":
            continue
        q = book.quality.copy()
        q[i, 2 * addr] = rng.random(n)
        alt[RETURNED[k]] = replace(book, quality=q)
    return book, codes, alt, SimpleNamespace(j=j, lead=lead)


def test_seven_components():
    b, z, v, view = case()
    storage = codes_to_grades(b, v, z)
    scores = validate(storage)
    i = np.arange(len(z))
    for k in [0, 1, 7, 8, 66, 100, 3098, 6000, *(ALL.index(k) for k in QUOTED)]:
        r = v[RETURNED[ALL[k]]] if ALL[k] in QUOTED else b
        f = r.quality[i, z[:, k]]
        s = b.truth[i, z[:, k]]
        expected = (
            sum(map(amount, f)),
            int(s.sum()) * SCALE,
            sum(map(amount, f[b.flags[:, 2]])),
            sum(map(amount, f[b.flags[:, 3]])),
        )
        assert totals(storage["table"][k]) == expected
        np.testing.assert_allclose(scores[:, k], np.bincount(b.article, weights=f))
    m = {
        MAIN: SimpleNamespace(
            code=z[:, ALL.index(FREE)], act=SimpleNamespace(mask=np.zeros(len(z), np.uint8))
        )
    }
    rows = list(diagnostic(b, v, m, view))
    assert rows[-1]["n"] == b.n and rows[0]["strongest_available"] >= rows[0]["answer"]
    storage["table"][0, 0] = 0
    with pytest.raises(ValueError):
        validate(storage)


def test_too_large_multiplicity_is_rejected():
    with pytest.raises(ValueError):
        weights([0, 5])
    with pytest.raises(ValueError):
        encode(np.zeros((1, 65536)))
