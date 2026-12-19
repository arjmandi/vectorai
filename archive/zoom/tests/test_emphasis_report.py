from itertools import product

import pytest

from experiments.emphasis_report import ALL, METHODS, read_book, summarize


def artificial(book, size, hard):
    x, z = [], []

    def header(k, s, j):
        return dict(
            split="val", book=book, branch=1 + j, method=ALL[k], slot=s, n=size, references=1
        )

    for k, s, j in product(range(len(ALL)), range(3), range(size)):
        top = 0.5
        if ALL[k] == "half":
            top += -0.1 if hard else 0.3
        if ALL[k] == "repeat":
            top += 0.05
        if ALL[k] == "distance_repeat":
            top += 0.01
        x.append(
            dict(
                **header(k, s, j),
                top=top,
                reciprocal=0.8,
                cosine=0.7,
                margin=-0.1,
                lexical=0.6,
                rr=0.75,
                rougeL=0.2,
                floor=0.14,
                words=50,
                runs=5,
            )
        )
    for j, k, s in product(range(size), range(len(METHODS)), range(3)):
        z.append(
            dict(
                **header(k, s, j),
                words=50,
                runs=5,
                tokens=48,
                prior=48,
                common=48,
                required=48,
                prior_words=50,
                common_words=50,
                required_words=50,
                blocked=1,
                steps=2,
            )
        )
    return x, z


def test_treatment_and_uncertainty():
    tables = {}
    for book, size, difficult in (("x", 14, False), ("y", 2, True)):
        tables[book] = read_book("val", book, size, *map(iter, artificial(book, size, difficult)))
    _, retention, summary, effects, changes, goals = summarize("val", tables, n=400)
    assert all(r["smallest"] == 1 for r in retention)
    assert all(r["references"] == 16 and r["flat"] == 16 for r in changes)
    assert all(r["top"] == pytest.approx(0.6) for r in summary if r["method"] == "half")
    assert all(r["point"] == 1 and r["lower"] == 0 for r in goals)
    did = [r for r in effects if r["before"] == "distance_repeat" and r["metric"] == "top"]
    assert len(did) == 4 and all(r["delta"] == pytest.approx(0.04) for r in did)


def test_integrity():
    for key in ("common", "prior_words", "required", "branch"):
        x, z = artificial("y", 2, True)
        z[0][key] = 0
        with pytest.raises(ValueError):
            read_book("val", "y", 2, iter(x), iter(z))
