import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.ladder import Proposal
from src.route import independent, solve
from src.route_watch import Score, bounds, edges
from src.subview import Pieces


@pytest.mark.parametrize("seed", range(60))
def test_exact_scope(seed):
    rng = np.random.default_rng(seed)
    length = rng.integers(1, 17, 10)
    markers = rng.random(length.sum()) < 0.25
    g = Proposal.build(length, markers)
    # Use some entire sentences and skip others.
    pos = g.positions[np.repeat(np.r_[True, False, True, rng.random(7) < 0.4], length)]
    k = min(len(pos), rng.integers(2, 20))
    seq = np.sort(rng.choice(np.arange(1, len(pos)), k - 1, replace=False))
    sizes = np.diff(np.r_[0, seq, len(pos)])
    target = rng.integers(0, 5, 21)
    applied = rng.integers(0, 5, len(pos))
    pieces = Pieces.from_terms(applied, target, sizes)
    report = Score.from_offer(pos, sizes, g.scope, pieces, target)
    left, right, a, b = edges(pos, sizes, g.scope)
    for i, j in zip(*np.triu_indices(k), strict=True):
        u, v = np.r_[0, sizes.cumsum()][[i, j + 1]]
        exact = LCSseq.similarity(applied[u:v], target)
        assert exact == report.match[i, j]
        assert int(left[i]) + int(right[j]) == g.scope.omitted(pos[u:v])
        assert a[i] == (u > 0 and pos[u] == pos[u - 1] + 1)
        assert b[j] == (v < len(pos) and pos[v] == pos[v - 1] + 1)
    oracle = solve(report.match)
    free = independent(report.match)
    outcome = report.evaluate(bounds(np.stack([oracle.starts, free])))
    assert outcome["regret"][0] == 0
    assert outcome["worst"][1] == 0
    assert outcome["lost"][0] == 0
    assert outcome["area"][1] + 1e-12 >= outcome["area"][0]
    assert report.accuracy(report.value[None])["mae"][0] == 0
