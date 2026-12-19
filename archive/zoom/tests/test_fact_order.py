from itertools import product

import numpy as np
import pytest

from src.fact_metrics import Rubric, answer, grade, matching, plain
from src.native import extension


@pytest.mark.parametrize("seed", range(200))
def test_priority(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 23
    y = np.concatenate(
        [np.r_[np.full(rng.integers(0, 20), j), [-1] * (j % 3)] for j in range(n)]
    ).astype("i")
    x = rng.normal(size=(len(y), 2)) * (1 if seed % 3 else 400.0)
    if seed % 4 == 0:
        x = (x * 2).round()
    if seed % 9 == 0:
        x.fill(0.3)
    t = (0.25, 0.6, 1.0, 2.0)[seed % 4]
    width = (1, 2, 7, 30, 100)[seed % 5]
    z = x / t
    index = extension("fact_order").Phrases(x, y, width, t)
    pairs = sorted(
        [
            (z[i, 0] + z[j, 1], i, j)
            for i in range(len(y))
            for j in range(i, min(i + width, len(y)))
            if y[i] == y[j] and y[i] >= 0
        ],
        key=lambda v: (-v[0], -z[v[1], 0], v[1], v[2]),
    )
    total = len(pairs)
    pos = 0
    assert index.take(0).shape == (0, 3)
    while pos < total:
        assert len(index) == total - pos
        k = rng.integers(1, 93)
        a = index.take(k)
        assert np.array_equal(a, pairs[pos : pos + k])
        pos += len(a)
    assert len(index) == 0
    assert index.take(4).shape == (0, 3)


def test_checks():
    build = extension("fact_order").Phrases
    with pytest.raises(ValueError):
        build(np.ones((3, 2)), [5, -1, 5], 1, 1)
    with pytest.raises(ValueError):
        build(np.ones((3, 2)), [0, 1, 1], 1, np.inf)
    with pytest.raises(ValueError):
        build(np.ones((3, 2)), [0, 1, 1], 0, 1)
    with pytest.raises(ValueError):
        build(np.ones((3, 2)), [0, 1, 1], 1, 1).take(-1)


@pytest.mark.parametrize("seed", range(80))
def test_max_matching(seed):
    rng = np.random.default_rng(seed)
    a = rng.random((1 + seed % 5, 1 + (seed // 5) % 5)) < 0.55
    graph = [np.flatnonzero(row).tolist() for row in a]
    # Every choice of at most one edge per prediction.
    value = max(len(set(v) - {-1}) for v in product(*[[-1, *h] for h in graph]))
    assert matching(graph) == value


def test_grades():
    raw = dict(
        answer="The Maze",
        answer_id="1",
        evidences=[["A", "ran", "Maze"], ["B", "ran", "Unknown"]],
        evidences_id=[["x", "ran", "1"], ["y", "ran", "2"]],
        supporting_facts=[["A", 0], ["B", 1]],
    )
    r = Rubric.load(raw, {"1": ["Labyrinth"]})
    scores = r.scores(
        "Labyrinth", {("a", 0), ("B", 1)}, [["A", "ran", "Labyrinth"], ["A", "ran", "MAZE"]]
    )
    assert scores["em"] == scores["sp_em"] == scores["joint_em"] == 1.0
    assert scores["literal_em"] == scores["distinct_em"] == 0.0
    assert scores["distinct_f1"] == 0.5
    assert plain("The Maze.") == "the maze" and answer("The Maze.") == "maze"
    assert grade("yes", "yes or no")[1] == 0.0
    assert grade("", "") == (1, 0.0, 0.0, 0.0)
