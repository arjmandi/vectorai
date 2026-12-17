from collections import defaultdict

import numpy as np
import pytest

from experiments.portrait_report import panel, report


def artificial():
    rows = defaultdict(dict)
    for book, n in (("x", 2), ("y", 5)):
        for branch in range(n):
            for slot in range(3):
                for name in ("portrait", "initial", "prior_one", "prior_two"):
                    top = (
                        0.9
                        if name == "portrait"
                        else 0.4
                        if name == "initial"
                        else float((book == "x") == (name == "prior_one"))
                    )
                    row = dict(
                        book=book,
                        branch=branch + 1,
                        slot=slot,
                        references=2,
                        n=n,
                        cosine=0.7,
                        top=top,
                        reciprocal=1.0,
                        margin=0.2,
                        rougeL=0.2,
                        words=41,
                        runs=2,
                        lost=0,
                    )
                    rows[name][(book, branch + 1, slot)] = row
    return rows


def test_equal_title_and_reselection():
    entries = artificial()
    _, summary, effects, moves = report("study", entries, n=1000)
    assert len(summary) == 16 and sum(r["flat"] for r in moves) == 7 * 12
    value = next(
        r
        for r in effects
        if r["control"] == "prior_best" and r["metric"] == "top" and r["slot"] == -1
    )
    assert np.isclose(value["delta"], 0.4)
    assert np.isclose(value["low"], -0.1)
    assert np.isclose(value["high"], 0.4)
    assert value["chapters"] == 7 and value["references"] == 14
    assert all(r["top"] == pytest.approx(0.5) for r in summary if r["method"].startswith("prior_"))


def test_changed_incidence():
    entries = artificial()
    t = next(iter(entries["portrait"].values()))
    for key, value in (("references", 4), ("lost", 1), ("top", 2.0), ("words", 65)):
        old = t[key]
        t[key] = value
        with pytest.raises(ValueError):
            panel(entries)
        t[key] = old
