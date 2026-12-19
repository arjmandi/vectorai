from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.absence_grade import Decision
from experiments.density_clock import check, chunks
from experiments.density_report import crossings, tables
from src import absence_broadcast, absence_memory, density
from src.absence_archive import ROLES
from src.absence_decision import PEAK
from src.absence_work import Fixed
from src.density import METHODS, build, expand, payload, single
from src.fact_codec import RELATIONS

START = [Fixed("A", "abc", "father"), Fixed("B", "xyz", "mother"), Fixed("A", "abc", "mother")]


def test_requests():
    one = list(expand(START))
    assert len(one) == 25 and one[0] == START
    assert len(one[1]) == 1
    assert all(len(r) == 2 for r in one[2:])
    assert len({q for group in one for q in group}) == 50
    assert one == list(expand(START))
    assert set(q.property for group in one for q in group if q.title == "A") == set(ROLES)
    assert list(chunks([], False)) == []
    with pytest.raises(ValueError):
        list(expand([*START, START[0]]))
    with pytest.raises(ValueError):
        list(expand([]))


def test_measure():
    rows = [
        dict(
            round=k,
            method=name,
            run=r,
            digest="valid",
            served=2 * k,
            elapsed=(k + r * 0.1 if name in ("native", "original") else 1.5 + r * 0.1),
        )
        for k in (1, 2, 3, 4)
        for name in METHODS
        for r in (0, 1)
    ]
    values = tables(pd.DataFrame(rows))
    crosses = crossings(values)
    got = [
        x
        for x in crosses
        if x["method"] == "compact" and x["control"] == "direct" and x["threshold"] == 2.0
    ]
    assert {x["round"] for x in got} == {4}
    check(rows, METHODS)
    rows[1]["digest"] = "invalid"
    with pytest.raises(ArithmeticError):
        check(rows, METHODS)
    with pytest.raises(ArithmeticError):
        tables(pd.DataFrame(rows))


@dataclass
class Source:
    ids: np.ndarray
    shape: np.ndarray
    left: np.ndarray
    right: np.ndarray


def document(keys):
    return [
        Source(
            np.arange(5) + ord(t),
            np.array([1, 4, 4, 4, 2]),
            np.array([0, 0, 1, 2, 0]),
            np.array([0, 1, 2, 3, 0]),
        )
        for t, s in keys
    ]


@pytest.mark.parametrize("seed", range(17))
def test_representations(monkeypatch, seed):
    for obj in (absence_broadcast, absence_memory, density):
        monkeypatch.setattr(obj, "codes", document)
    choice = Decision("x", "x", True, PEAK, -0.4)
    t = torch.from_numpy(
        np.random.default_rng(seed).standard_normal((2, 5, len(RELATIONS), 2), dtype="f")
    )

    def writer(ids, shape):
        return t[ids[:, 0] - ord("A")]

    wave = list(expand(START))
    results = {}
    for name in METHODS:
        obj = build(name, writer, choice)
        out = []
        for group in [wave[0], [q for a in wave[1:] for q in a]]:
            replies, steps, _ = obj(group)
            assert len(steps) == len(group)
            out.extend(replies)
        amount, fmt = payload(name, obj)
        assert bool(amount) == (fmt != "none")
        results[name] = out
    assert all(out == results["original"] for out in results.values())


def test_bad_row():
    for value in (b"", b"\0\0", b"\2", b"\1\1\0\1\0"):
        with pytest.raises(ValueError):
            single(value, 4)
