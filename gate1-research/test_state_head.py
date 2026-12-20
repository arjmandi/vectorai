from types import SimpleNamespace

import numpy as np
import pytest
import state_head
from relation_evidence import pattern


def test_gate_accepts_proven_exact(monkeypatch):
    net = SimpleNamespace(training=False)
    monkeypatch.setattr(state_head, "project", lambda *a: (None, None, None))
    monkeypatch.setattr(state_head, "nearest", lambda *a: np.array([0]))
    monkeypatch.setattr(state_head, "context", lambda m, x: x)
    monkeypatch.setattr(state_head, "embeddings", lambda m: np.array([[1.0], [2.0]]))

    def solve(h, *args, **kwargs):
        return np.array([1]), dict(initial_sse=(h.item() - 1) ** 2, final_sse=(h.item() - 2) ** 2)

    monkeypatch.setattr(state_head, "optimize", solve)
    x, report = state_head.revise(np.array([[2.0]]), net, None, None)
    assert x.tolist() == [1] and report["accepted"] and report["resulting_sse"] == 0
    x, report = state_head.revise(np.array([[2.01]]), net, None, None)
    assert x.tolist() == [0] and not report["accepted"]
    with pytest.raises(ValueError):
        state_head.revise(np.array([[np.inf]]), net, None, None)


def test_disjoint_failure_types():
    found = []
    for exact in (0, 1):
        for located in (0, 1):
            found.append(pattern(dict(exact=exact, located=located, verified=0)))
    assert len(set(found)) == 4
    assert pattern(dict(verified=1)) not in found
