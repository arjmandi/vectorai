from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from src.kapok_decide import DIRECT, HEADS, METHODS, RAW, VOTE, L, choice, controls, verify


def test_ties_and_null():
    x = np.array(
        [[-8.0, 1.0, -np.inf], [-8.0, 7.0, -4.0], [1.0e3, -9.0, -100.0], [1.0e3, -9.0, -1.0]]
    )
    ptr = np.array([0, 2, 4])
    ids, s = choice(x, ptr)
    assert ids.tolist() == [[0, 1, 1], [0, 0, 1]]
    for j, (a, z) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        for t in range(x.shape[1]):
            actual = x[a:z, t]
            assert s[j, t, 1] == actual.max()
            assert np.isclose(s[j, t, 0], actual.max() - logsumexp(np.r_[0.0, actual]))


def test_controls_and_ids():
    rng = np.random.default_rng(42)
    ptr = np.array([0, 30, 190, 228])
    data = {n: rng.normal(size=ptr[-1]) for n in RAW + VOTE}
    data.update(loc_context=rng.random(ptr[-1]), parts=rng.integers(1, 7, ptr[-1]))
    data["parts"][ptr[:-1]] = 1
    for name in HEADS:
        data[name][1] = 100.0
        data["parts"][1] = 2
    batch = SimpleNamespace(column=data.__getitem__, ptr=ptr)
    v = controls(batch)
    assert v.shape == (ptr[-1], len(DIRECT))
    assert len(set(METHODS)) == len(METHODS)
    logit = rng.normal(size=(ptr[-1], L))
    id_, s = choice(np.column_stack([logit, v]), ptr)
    for k in HEADS:
        assert id_[0, METHODS.index(k + "_0")] == 1
        assert id_[0, METHODS.index(k + "_0_single")] != 1
    d = dict(
        logits=logit,
        choice=id_,
        scores=s,
        ptr=ptr,
        support=np.ones(ptr[-1], "u2"),
        outer=np.tile([0, 1], (ptr[-1], 1)),
    )
    assert verify(d) is d
