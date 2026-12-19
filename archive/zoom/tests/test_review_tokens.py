from types import SimpleNamespace

import numpy as np
import pytest

from src.review_tokens import Tape


class Tokens:
    def __init__(self):
        self.keys = {"[CLS]": 1, "[SEP]": 2}

    def no_truncation(self):
        pass

    def no_padding(self):
        pass

    def token_to_id(self, name):
        return self.keys.get(name)

    def encode_batch(self, strings, add_special_tokens):
        assert not add_special_tokens
        return [SimpleNamespace(ids=list(map(ord, s))) for s in strings]


def naive(q, d):
    first_longer = len(q) > len(d)
    while len(q) + len(d) > 381:
        if len(q) > len(d) or (len(q) == len(d) and not first_longer):
            q = q[:-1]
        else:
            d = d[:-1]
    return [1, *map(ord, q), 2, *map(ord, d), 2]


def test_pairs(tmp_path):
    t = Tokens()
    rng = np.random.default_rng(42)
    lens = [0, 1, 188, 189, 190, 191, 192, 380, 381, 382, 661, 890]
    docs = ["x" * k for k in lens] + ["", "café", "ΩΓα"] + ["q"] * 280
    prompt = ["y" * k for k in lens] + ["é" * 1000, "😄", " x "]
    file = tmp_path / "source.npz"
    Tape.write(t, docs, file)
    src = Tape.open(file)
    assert len(src.ids) == sum(min(381, len(x)) for x in docs)
    order = np.vstack([rng.permutation(len(docs)) for _ in prompt])
    handle = src.ask(t, prompt, order)
    for i, q in enumerate(prompt):
        for j, k in enumerate(order[i]):
            expected = naive(q, docs[k])
            np.testing.assert_array_equal(handle.row(i, j), expected)
            assert len(expected) == handle.prices[i, j]


@pytest.mark.parametrize("names", [[[-1]], [[2]], [[]], [[0.0]], [[0], [1]], [1]])
def test_bad_request(tmp_path, names):
    file = tmp_path / "source.npz"
    t = Tokens()
    Tape.write(t, ["cat", "dog"], file)
    with pytest.raises(ValueError):
        Tape.open(file).ask(t, ["a"], names)


def test_tape_checks(tmp_path):
    file = tmp_path / "source.npz"
    t = Tokens()
    with pytest.raises(ValueError):
        Tape.write(t, [], file)
    Tape.write(t, ["", ""], file)
    tape = Tape.open(file)
    assert tape.ask(t, [""], [[1]]).row(0, 0).tolist() == [1, 2, 2]
    t.keys["[SEP]"] += 1
    with pytest.raises(ValueError):
        tape.ask(t, [""], [[1]])
    del t.keys["[CLS]"]
    with pytest.raises(ValueError):
        Tape.write(t, ["a"], file)
    np.savez(file, ids=[1, 2], original=[2, 1], offsets=[0, 1, 2], boundary=[1, 2])
    with pytest.raises(ValueError):
        Tape.open(file)
