"""Paired source accounting. One-sided hits at different questions cannot make a pair."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from counter_head import Individual
from counter_report import aggregate, pair, weigh
from counter_write import ARMS
from relation_head import Head


def reader(yes, sites):
    return dict(
        edits=sites,
        verified=sum(yes),
        top1=9,
        exact_string=0,
        sse=2.0,
        trace=[
            dict(qid=str(i), verified=y, levels=[y, y, 0], located=y, exact=y)
            for i, y in enumerate(yes)
        ],
        write=dict(rate=dict(header=32, regions=8, signs=64), write_s=1.0, pre_s=0.25, fit_s=0.75),
        read_s=3.0,
        wall_s=3.1,
        solve_s=1.0,
        qa_s=1.0,
        lex_s=1.0,
        calls=1,
        peak=32,
        peak_mlx=16,
    )


def fixture(i):
    versions = {}
    for label, yes, edits in (("before", [1, 0, 1], [1, 1]), ("after", [0, 1, 1], [1, 0])):
        arms = {m: reader(yes, edits) for m in ARMS}
        arms["prior"] = reader([1, 1, 1] if i == 1 else [0, 0, 0], edits)
        arms["nominal"] = reader([1, 1, 1] if i == 0 else [0, 0, 0], edits)
        versions[label] = dict(
            teacher=reader([1, 1, 1], [1, 1]),
            outcomes=arms,
            selected="single",
            center=8.0,
            energy=10.0,
            source_bytes=50,
            encoded_s=1.0,
        )
    return dict(
        i=i,
        group=i,
        n=10,
        targets=[5],
        positions=[2, 5],
        questions=3,
        sides=versions,
        cap=48,
        elapsed_s=3.0,
        writer_peak=90,
        writer_peak_mlx=32,
    )


def test_paired_score():
    r = pair(fixture(0), "field")
    assert r["before"] == r["after"] == 2
    assert r["both"] == 1 and r["preserved"] == 1
    assert r["edited_both"] == 1 and r["targets_both"] == 0
    assert r["raw_112"] == 1 and r["raw_224"] == 0
    metrics, summary = weigh([r], np.ones((2, 1)))
    np.testing.assert_array_equal(metrics["rrse"], [50, 50])
    assert summary["questions"] == 3 and np.isclose(summary["zoom_mean"], 200 / 9)


def test_reselection():
    seq = [fixture(i) for i in range(2)]
    audit, summaries, tests, costs, _ = aggregate(seq, 768, [dict(possible=3)] * 2)
    assert audit["groups"] == 2 and audit["questions"] == 6
    assert len(summaries) == len(ARMS) + 2 and audit["passed"] == 0
    e = next(t for t in tests if t["metric"] == "both")
    assert np.isclose(e["gain"], -100 / 6) and np.isclose(e["lo"], -200 / 3)
    assert costs[-1]["method"] == "selector" and costs[-1]["total_bytes"] == 192
    assert costs[-1]["write_s"] == 43.0 and costs[-1]["separate_s"] == 56.0
    with pytest.raises(ValueError):
        aggregate(seq, 768, [dict(possible=2)] * 2)


def test_individual_no_answer_reuse(monkeypatch):
    visits = []

    def record(self, tok, ids, queries):
        assert len(queries) == 1
        visits.append(queries[0])
        return np.array([[0, 1]])

    monkeypatch.setattr(Head, "spans", record)
    unit = object.__new__(Individual)
    questions = ["a", "b", "a"]
    assert unit.spans(None, None, questions).shape == (3, 2)
    assert visits == questions


def test_identical_prompt_disagreement(monkeypatch):
    def inconsistent(self, tok, ids, queries):
        self.counter += 1
        return np.array([[self.counter, self.counter + 1]])

    monkeypatch.setattr(Head, "spans", inconsistent)
    unit = object.__new__(Individual)
    unit.counter = 0
    with pytest.raises(ValueError):
        unit.spans(None, None, ["a", "a"])
