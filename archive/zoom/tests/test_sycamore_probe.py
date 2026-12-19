import numpy as np

from src.hazel import END, Tree
from src.hazel_flow import edges
from src.sycamore_probe import Probe


def inputs():
    rows = np.array([[7] * 6, [7, 6, 6, 6, 6, 6], [1] * 6, [2] * 6, [3] * 6])
    z = np.column_stack(
        ([3, 4, 5, 7, 9], [0, 0, 0, 1, 1], [0] * 5, [0, 0, 0, 1, 1], [0] * 5, [6] * 5, rows)
    )
    arcs = edges(Tree.make(rows))
    question = [[], [(0, 3, 6, 0, ""), (1, 7, 10, 1, "")], z]
    # Root edges ordered 1,2,3,7. Last branch has probabilities 0.2 and 0.8.
    logits = np.log([0.1, 0.15, 0.05, 0.6, 0.1, 0.4])
    d = dict(
        edges=arcs,
        logp=logits,
        nominated=np.array([[0, 3, 1, 2]]),
        cuts=np.array(
            [
                [0, 1, 1, 4],
                [0, 2, 2, 5],
                [0, 3, 3, END],
                [3, 3, 3, END],
                [1, 1, 1, 7],
                [2, 1, 1, END],
            ]
        ),
        ends=np.log([[0.5, 0.5], [0.4, 0.6], [0.9, 0.9], [0.1, 0.1], [0.5, 0.5], [0.1, 0.1]]),
    )
    return question, d


def test_censoring_and_branch_budget():
    query, raw = inputs()
    a = Probe.read(query, raw, "first")
    assert a.count == 4
    b = Probe.read(query, dict(logp=raw["logp"][:4], edges=raw["edges"][:4]), "first")
    assert np.array_equal(a.pmf, b.pmf) and np.array_equal(a.value, b.value)
    z = Probe.read(query, dict(logp=raw["logp"], edges=raw["edges"]), "prefix")
    np.testing.assert_allclose(z.pmf[:, 2], np.array([0.48, 0.12, 0.1, 0.15, 0.05]) / 0.9)
    h = Probe.read(query, raw, "copy")
    assert np.array_equal(z.pmf, h.pmf)
    np.testing.assert_allclose(h.trace[0].mass, [0.5, 0.2, 0])
    assert abs(h.trace[0].residual - 0.3) < 1.0e-12
    assert h.trace[1].residual == 1.0


def test_parent_edges_and_position_order():
    query, raw = inputs()
    h = Probe.read(query, raw, "copy")
    spans = np.array([[3, 5], [7, 10], [6, 7], [1, 2], [3, 6], [3, 5]])
    pg = np.array([0, 1, 1, 0, 0, 0])
    ptr = np.array([0, 6, 11])
    names, x = h.summaries(spans, pg, ptr)
    assert np.array_equal(x[0], x[-1])
    v = dict(zip(names, x.T, strict=True))
    np.testing.assert_allclose(v["copy_end_paired"], [0.2, 0, 0, 0, 0, 0.2])
    np.testing.assert_array_equal(v["copy_end_visible"], [1, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(
        v["copy_legal_inside"], [0.6 / 0.9, 0.2 / 0.9, 0, 0, 0.7 / 0.9, 0.6 / 0.9], atol=1.0e-7
    )
    assert v["copy_legal_behind"][2] == 0
    assert v["copy_end_closeness"][2] < 1
    assert x.shape == (len(spans), len(set(names)))
    shuf = [4, 3, 0, 1, 5, 2]
    k, y = h.summaries(spans[shuf], pg[shuf], ptr)
    assert k == names and np.array_equal(x[shuf], y)
    # A preference to stop at the very end of a fragment is unobservable.
    changed = raw["ends"].copy()
    changed[raw["cuts"][:, 3] == END] = -100
    t = Probe.read(query, dict(raw, ends=changed), "copy")
    assert np.array_equal(t.summaries(spans, pg, ptr)[1], x)
