from collections import Counter

import numpy as np
import pytest

from src.tangent import Memory, Regression, average, constraints, match, response
from src.tangent_choice import RULES, candidates, choose


def grid(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(64, 5))
    val = rng.normal(size=(36, 5))
    mem = Memory(rng.normal(size=(120, 5)), np.zeros(120), rng.normal(size=(120, 4)))
    t = response(q, mem)
    v = response(val, mem)
    pc = average(mem, 16)
    mom = Regression(q, match(mem, pc), t).fit(0.001)
    rows = []
    for group in ("am", "omp", "kvs"):
        rows += candidates(group, pc, q, t, val, v, "standard")
        rows += candidates(group + "_rel", pc, q, t, val, v, "relative")
    rows += candidates("pc", pc, q, t, val, v, "keys")
    rows += candidates("moment", mom, q, t, val, v, "keys", constraints(mem, mom))
    for label in ("direct64", "direct256", "field64", "field256"):
        syn = Memory(mom.k + rng.normal(size=mom.k.shape) * 0.1, mom.b, mom.v)
        mode = "learned" if label.startswith("field") else "keys"
        rows += candidates(label, syn, q, t, val, v, mode)
    return rows, val, v


@pytest.mark.parametrize("seed", [1, 2, 18])
def test_heldout_and_matched_predictions(seed):
    rows, val, truth = grid(seed)
    assert len(rows) == 108
    assert Counter(z.pool for z in rows) == Counter(direct=38, field=62, matched=8)
    for r in rows:
        np.testing.assert_allclose(r.loss, response(val, r.memory).loss(truth), rtol=1e-14)
        if r.pool == "direct":
            assert not r.group.startswith("field") and r.deriv == 0 and not r.exact
    a = choose(rows)
    b = choose(list(reversed(rows)))
    assert tuple(a) == RULES
    assert all(a[k] is b[k] for k in RULES)
    assert a["field"].group == a["field_plain"].group
    assert a["synth"].group == a["synth_field"].group
    assert a["moment_exact"].exact
    assert a["pc"].reg < 0 and a["pc_fit"].reg > 0
    for name in ("direct", "field"):
        assert a[name].loss == min(r.loss for r in rows if r.pool == name)
    with pytest.raises(ValueError):
        choose(rows + [rows[-1]])
    with pytest.raises(ValueError):
        choose(rows[:4])
