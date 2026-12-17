import re
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.common import tokens
from src.beech import STRATEGIES, compile_block, engine, prepare, run
from src.plum import Source, menu, probabilities, tickets


def make(text):
    return np.array([m.span() for m in re.finditer(r"\S", text)])


@pytest.mark.parametrize(
    "text",
    [
        "x",
        "A the AN",
        "a.....a",
        "ὈΔΥΣΣΕΎΣ ΟΣΟΣ, Σ-ΟΣΣ",
        "the! A! not-a-prefix.",
        "0 ΑΣΣ' ΑΊΣ·,🇲🇦   thing",
        "red　The an't it? \na a\ta/b/c",
        "AA！“»t-1'    a’an»+",
        "家中有人，风·吹。",
        "\tA  the ,.,, \n_  5:15 😀🤳 __—1234\t",
        "x " * 70,
        "y" * 100,
        "Y\\Ö¿...:now. a:2 §:the😄",
    ],
)
def test_fragments(text):
    pos = make(text)
    data, terms = compile_block(text, pos, tokens)
    model = engine()
    k = model.add(*data)
    a, b = menu(len(pos))
    stream = model.display(k)
    for i, j, row in zip(a, b, stream, strict=True):
        expected = tokens(text[pos[i, 0] : pos[j, 1]])
        assert [terms[w] for w in row if w >= 0] == expected
        assert np.all(row[len(expected) :] == -1)
    assert model.bytes() == sum(x.nbytes for x in data)
    assert model.retained() >= model.bytes()


@pytest.mark.parametrize("seed", range(104))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 33))
    words = rng.choice(
        ["an", "a", "green", "red", "RED", "apple", "—", "*", "e", "1", "??", "#", "café"], n
    )
    delim = rng.choice([" ", "\n", "-", "  ", "/", ""], n)
    text = ""
    pos = []
    for z, b in zip(words, delim, strict=True):
        pos.append((len(text), len(text) + len(z)))
        text += z + b
    pos = np.array(pos)
    prep = Source.make(text, pos, tokens)
    y = rng.integers(-3, 4, (6, n, 2)).astype("f")
    if seed % 3 == 0:
        y = rng.normal(size=y.shape).astype("f")
    y[-1] = 0
    keep = rng.random(y.shape[:2]) > 0.25
    keep[:, 0] = True
    y[~keep] = -np.inf
    offer = SimpleNamespace(span=pos, ptr=np.array([0, n]), scores=y[None], pages=np.array([0]))
    lib = prepare(offer, [text], tokens)
    book = lib[0]
    temps = np.array([0.25, 0.25, 0.5, 0.5, 1.0, 2.0])
    v = prep.combine(y)
    _, c = probabilities(v, temps)
    for d in (1, 6, 12, 25):
        w = tickets(c, d)
        mass = book.masses(y, temps, d)
        np.testing.assert_array_equal(mass[:, prep.first, prep.last - prep.first], w)
        ref = prep.words.read(v, w, 5)
        previous = None
        for k, name in enumerate(STRATEGIES):
            q = run(lib, offer, temps, name, d)[0]
            target = prep.intervals(ref[:, 0 if k == 0 else 2])
            np.testing.assert_array_equal(q[:, :2], target)
            np.testing.assert_array_equal(q[:, 3], np.isfinite(v).sum(1))
            if k:
                np.testing.assert_array_equal(q[:, 5], w[np.arange(len(y)), v.argmax(1)])
                if previous is not None:
                    assert np.all((q[:, 2] > 0) >= (previous > 0))
                previous = q[:, 2]


@pytest.mark.parametrize("seed", range(18))
def test_padded_repeated(seed):
    rng = np.random.default_rng(seed)
    words = ["x", "y", "z", "a", "x"]
    n = int(rng.integers(48, 180))
    text = " ".join(rng.choice(words, n))
    s = make(text)
    assert len(s) == n
    data = Source.make(text, s, tokens)
    x = rng.normal(size=(4, n + 6, 2)).astype("f")
    x[:, n:] = -np.inf
    x[0, 0, 0] = 30
    v = data.combine(x[:, :n])
    t = np.array([0.25, 0.5])
    _, cdf = probabilities(v, np.tile(t, 2))
    w = tickets(cdf, 25)
    ref = data.words.read(v, w, 5)
    b = engine()
    b.add(*compile_block(text, s, tokens)[0])
    for m in range(7):
        out = b.answer(np.zeros(4, "i"), x, t, m, 25)
        np.testing.assert_array_equal(out[:, :2], data.intervals(ref[:, 2 if m else 0]))
    with pytest.raises(ValueError):
        b.answer(np.ones(4, "i"), x, t, 1, 25)
    x[1, -1] = 0
    with pytest.raises(ValueError):
        b.answer(np.zeros(4, "i"), x, t, 1, 25)


def test_checks():
    reader = engine()
    s = make("red apple")
    a, _ = compile_block("red apple", s, tokens)
    for j in range(len(a)):
        arrays = [x.copy() for x in a]
        arrays[j].flat[0] = -1
        with pytest.raises(ValueError):
            reader.add(*arrays)
    with pytest.raises(ValueError):
        reader.display(-1)
    for bad in (np.nan, -np.inf, np.inf, 1e8):
        x = np.full((2, 3, 2), bad, "f")
        with pytest.raises(ValueError):
            reader.masses(x, np.array([1.0]), 5)
    x = np.zeros((4, 3, 2), "f")
    for mode, d, t in (
        (-1, 3, [1]),
        (7, 3, [1]),
        (1, 0, [1]),
        (1, 26, [1]),
        (1, 1, []),
        (1, 3, [1] * 3),
    ):
        with pytest.raises(ValueError):
            reader.answer(np.zeros(4, "i"), x, np.array(t, float), mode, d)
    for t in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            reader.masses(x, np.array([t], float), 2)
    with pytest.raises(ValueError):
        reader.masses(np.empty((1, 385, 2), "f"), np.ones(1), 5)


def test_no_space():
    text = "X" * 384
    s = make(text)
    a, _ = compile_block(text, s, tokens)
    assert len(a[-1]) == len(menu(384)[0])
    r = engine()
    r.add(*a)
    q = np.zeros((1, 384, 2), "f")
    v = r.answer(np.zeros(1, "i"), q, np.ones(1), 6, 25)
    assert v[0, 3] == len(a[-1]) and v[0, 0] == 0
