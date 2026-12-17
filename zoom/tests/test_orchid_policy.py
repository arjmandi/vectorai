import numpy as np
import pytest

from src.edit_graph import Paths
from src.orchid_model import NO_SLOPE, PHYSICAL
from src.orchid_policy import ALL, chosen, literal, paths


def test_controls():
    assert len(set(ALL)) == len(ALL) == 2268
    s = np.zeros((len(ALL), 3))
    v = chosen(s)
    assert len(v) == 77 and v["selected"].kind == "tangent"
    assert v["attention_match"].source[1:] == v["selected"].source[1:]
    assert v["leader"].kind in NO_SLOPE and v["new_mean"].kind in PHYSICAL
    assert not v["selected"].free and v["selected_free"].free
    bad = s.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        chosen(bad)


def test_worst_level():
    s = np.zeros((len(ALL), 3))
    pick = [i for i, t in enumerate(ALL) if t.kind == "finite" and not t.free]
    s[pick[0]] = [0.0, 0.9, 1.0]
    s[pick[-1]] = [0.2, 0.2, 0.2]
    choices = chosen(s)
    assert choices["selected"] == ALL[pick[-1]]
    assert choices["new_mean"] == ALL[pick[0]]


@pytest.mark.parametrize("seed", range(3))
def test_exact_batch(seed):
    rng = np.random.default_rng(seed)
    graph = Paths(rng.uniform(size=(7, 8)) < 0.55, rng.uniform(size=(8, 9)) < 0.25)
    keys = {v.source for v in ALL} | {"direct", "projection"}
    bank = {k: [rng.normal(size=m) if seed else np.zeros(m) for m in graph.size] for k in keys}
    x = paths(graph, bank, ALL)
    assert np.array_equal(x, [literal(graph, bank, q) for q in ALL])
