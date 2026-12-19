from types import SimpleNamespace

import numpy as np
import pytest

from src.fact_codec import RELATIONS, encode
from src.fact_history import Registry, coordinates, position
from src.fact_index import Archive, Slice
from src.two_coordinates import Surface
from src.two_roles import source_key


class Letters:
    def encode_batch(self, texts, add_special_tokens):
        assert not add_special_tokens
        return [
            SimpleNamespace(ids=[ord(c) for c in s], offsets=[(i, i + 1) for i in range(len(s))])
            for s in texts
        ]


def sample(seed):
    rng = np.random.default_rng(seed)
    for i in range(1, 23):
        title = f"A{i}"
        lines = ["b" * rng.integers(1, 26), "K".join(["é7"] * rng.integers(1, 8)), "M" * i]
        yield (
            source_key(title, lines),
            title,
            lines,
            sorted(rng.choice(len(RELATIONS), size=1 + i % 8, replace=False).tolist()),
        )


def dummy(x, y):
    # Depends on the token, flags and channel, with unequal start and end values.
    z = x.astype("f") * 11 + y.astype("f")
    r = z[:, :, None] + np.arange(len(RELATIONS))[None, None, :] / 64
    return np.stack((r, -r), axis=-1).astype("f")


@pytest.mark.parametrize("seed", range(48))
def test_retention(seed, tmp_path):
    examples = list(sample(seed))
    length = 30 + seed
    archive = Archive.from_sources(examples, length, Letters())
    name = tmp_path / "list.npz"
    archive.store(name)
    other = Archive.open(name)
    field = Slice.write(other, dummy, 50 * seed + 1)
    whole = Slice.write(other, dummy, 3 * seed + 1, all_channels=True)
    for i, (h, title, lines, roles) in enumerate(examples):
        doc = encode(title, lines, length, Letters())
        x = dummy(doc.ids[None], doc.shape[None])[0]
        np.testing.assert_array_equal(other.targets(i), roles)
        for r in roles:
            c, scores = field.get(h, RELATIONS[r])
            np.testing.assert_array_equal(c.ids, doc.ids)
            np.testing.assert_array_equal(scores, x[:, r, :])
            np.testing.assert_array_equal(scores, whole.get(h, RELATIONS[r])[1])
    assert len(whole.scores) == len(other.data.ids) * len(RELATIONS)


def test_refuse():
    examples = list(sample(177))
    with pytest.raises(ValueError):
        Archive.from_sources(examples + examples, tok=Letters())
    with pytest.raises(ValueError):
        Archive.from_sources([(examples[0][0], "wrong", ["h"], [3])], tok=Letters())
    archive = Archive.from_sources(examples, tok=Letters())
    with pytest.raises(ValueError):
        Slice.write(archive, lambda x, y: x)
    with pytest.raises(ValueError):
        Slice.write(archive, lambda x, y: dummy(x, y) * np.nan)


@pytest.mark.parametrize("seed", range(100))
def test_provenance(seed):
    rng = np.random.default_rng(seed)
    n = 120
    source = "".join(rng.choice(list("AabcśD3🪐"), size=n))
    a, b = sorted(rng.choice(n, 2, replace=False))
    left = (" " * (1 + seed % 9)).join(source[: b + 1])
    whole = [left, source[b + 1 :]]
    p = Surface.from_lines(whole)
    first, last = a * (2 + seed % 9), b * (2 + seed % 9) + 1
    assert coordinates(p, 0, first, last, left) == (a, b + 1)
    table = Registry({"one": {source: {"chief": [[[(a, b + 1)], 1]]}}}, {}, {})
    lines = ["", source[:a], "", "  " + " ".join(source[a:]) + "  "]
    found = table.find("one", lines, "chief")
    assert len(found) == 1
    j, begin, end = found[0]
    assert "".join(lines[j][begin:end].split()) == source[a : b + 1]
    assert not table.find("one", ["R" + source], "chief")
    assert not table.find("one", [source[:b], source[b:]], "chief")
    assert not table.find("two", lines, "chief")
    assert not table.find("one", lines, "second")
    assert position(p, whole, a, b + 1) == (0, first, last)
