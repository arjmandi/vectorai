import numpy as np
import pytest

from src.grove import Request
from src.grove_model import METHODS, detail, observations, select_field, source
from src.grove_profile import RAW, STORED, density, primitive, profile
from src.guten import Shelf
from src.guten_clauses import all_cells, inputs
from src.guten_session import blank
from src.pool_rank import lexical, single
from tests.test_grove import sample


@pytest.mark.parametrize("key", METHODS)
def test_invariant_inputs(key):
    s = Shelf.build(["Book %s. " % i + "All the flowers were red. " * (i + 1) for i in range(32)])
    lib = inputs(s)
    q = ["what color?", "where are the bees?"]
    a = lexical(s, lib[1], q)
    gen = np.random.default_rng(42)
    req = Request(sample(gen, 2, 1)[:, 0], sample(gen, 2, 6).astype("f"), np.array([3, 6]))
    data, _ = single(
        s,
        a,
        dict(passage=sample(gen, len(s.ptr) - 1, 1)[:, 0], child=sample(gen, len(s.lo), 1)[:, 0]),
        req.pooled,
    )
    data.update(blank(data))
    fields = {}
    for k in STORED:
        r = RAW.get(k, 8)
        directions = sample(gen, 64, r).reshape(2, 32, r, 384)
        fields[k] = profile(directions, req)
    data.update(cells=select_field(fields, key))
    x = observations(data, key, "initial")
    y = observations(data, key, "read")
    assert x.x.shape == (2, 32, 75) and y.x.shape == (2, 32, 124)
    data["reply_margin"][0, 0] = 30
    assert np.array_equal(x.x, observations(data, key, "initial").x)
    affected = (y.x != observations(data, key, "read").x).any(-1)
    assert affected[0, 0] and affected.sum() == 1
    i, j = all_cells((2, 32))
    for phase in ("syntax", "reply"):
        t = detail(lib, q, data, i, j, phase)
        g = t.groups
        weights = density(data["cells"])[i, j][g]
        got = primitive(weights, data["left"][i, j][g], data["right"][i, j][g], t.spans)
        assert np.allclose(t.x[:, t.names.index("cell_amount")], got[:, 1] - got[:, 0])
    if key in ("level1", "level2", "level4", "transfer"):
        assert source(key) == "eight"
