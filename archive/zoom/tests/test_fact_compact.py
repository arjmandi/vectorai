from itertools import product
from random import Random

import pytest

from src.fact_compact import FORMATS, Alphabet, Book, key, write
from src.two_roles import source_key


def code(j, x, y):
    return ((j + 1) << 48) | (x << 24) | y


def all_spans(lines):
    return [
        (j, x, y)
        for j, s in enumerate(lines)
        for x in range(len(s))
        for y in range(x + 1, len(s) + 1)
    ]


@pytest.mark.parametrize("seed", range(240))
def test_line_alphabet(seed):
    rng = Random(seed)
    lines = tuple("ᚪ" * rng.randrange(13) for _ in range(rng.randrange(14)))
    x = Alphabet(lines)
    spans = all_spans(lines)
    assert x.base == 1 + len(spans)
    assert x.unrank(0) is None
    for i, coords in enumerate(spans, 1):
        assert x.unrank(i) == coords and x.rank(*coords) == i
    k = rng.randrange(1, 35)
    samples = tuple(rng.choices([None, *spans], k=k))
    values = [code(*t) if t else 0 for t in samples]
    for m in FORMATS[1:]:
        data = x.encode(m, values)
        assert len(data) == x.width(m, k)
        assert x.decode(m, data, k) == samples
    assert 0 <= x.bits("axis", k) - x.bits("mixed", k) < k


def test_all_codes():
    alpha = Alphabet(("ab", "", "c"))
    for n in range(1, 5):
        records = set()
        for row in product([None, *all_spans(alpha.lines)], repeat=n):
            blob = alpha.encode("mixed", [code(*s) if s else 0 for s in row])
            assert blob not in records
            assert alpha.decode("mixed", blob, n) == row
            records.add(blob)
        assert len(records) == alpha.base**n


def make(seed):
    rng = Random(seed)
    rows = []
    for i in range(21):
        title = "A" * rng.randrange(1, 9)
        lines = ("Å 🕊\ufe0f", "", "a-a", "a-a", str(i), "  ")
        options = rng.choices(all_spans(lines), k=7)
        digest = key(title, lines)
        assert digest == source_key(title, lines)
        rows.append((digest, title, lines, [0, *[code(*s) for s in options]]))
    return sorted(rows)


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("mode", FORMATS)
def test_seek(tmp_path, seed, mode):
    path = tmp_path / "test.vfi"
    rows = make(seed)
    roles = tuple("abcdefgh")
    info = write(path, rows, roles, mode, 1 + seed, "demo")
    assert info["stored"] == path.stat().st_size
    with Book(path) as book:
        assert book.roles == roles
        assert list(book.titles()) == [(t, h) for h, t, _, _ in rows]
        for j, (h, t, lines, v) in enumerate(rows):
            record = book.locate(h)
            assert record == book.at(j)
            assert record.title == t and record.lines == lines
            if mode == "text":
                with pytest.raises(ValueError):
                    record.quote(0)
            else:
                assert record.quote(0) is None
                for i, a in enumerate(v[1:], 1):
                    r, x, y, s = record.quote(i)
                    assert s == lines[r][x:y] and a == code(r, x, y)
        with pytest.raises(KeyError):
            book.locate("0" * 64)
        with pytest.raises(IndexError):
            book.at(-1)


def test_refuse_damage(tmp_path):
    path = tmp_path / "test.vfi"
    rows = make(10)
    roles = tuple("abcdefgh")
    write(path, rows, roles, "mixed", 3, "demo")
    data = path.read_bytes()
    for bad in (
        data[:5],
        data[:-1],
        bytes([0]) + data[1:],
        data[:251] + bytes([data[251] ^ 2]) + data[252:],
        data[:-1] + bytes([data[-1] ^ 1]),
    ):
        path.write_bytes(bad)
        with pytest.raises(ValueError), Book(path) as book:
            book.at(len(rows) - 1)
    with pytest.raises(ValueError):
        write(path, [rows[0], *rows], roles, "raw", 3, "demo")
    with pytest.raises(ValueError):
        write(path, rows, roles, "mixed", 0, "demo")
    with pytest.raises(ValueError):
        Alphabet(("x",)).rank(0, 0, 2)
    with pytest.raises(ValueError):
        Alphabet(("x",)).decode("mixed", b"\xff", 2)
