from dataclasses import replace

import numpy as np
import pytest

from src.bearings import rank
from src.compass import Packet, Plan, Reader, Shared, unit
from src.shelves_read import Lexicon, Reference


@pytest.mark.parametrize("kind", ["tilt", "max"])
@pytest.mark.parametrize("width", [0, 16])
def test_same_answers(kind, width):
    rng = np.random.default_rng(16)
    table = Shared(
        unit(rng.normal(size=(49, 16))).astype("<f2"),
        np.eye(16, dtype="<f4"),
        np.eye(16, dtype="<f4"),
    )
    ptr = np.arange(0, 751, 15)
    ids = rng.integers(49, size=ptr[-1], dtype="u2")
    plan = Plan.make(ids, ptr, 49, table.digest(), 16, True)
    packet = Packet.read(
        plan.write(
            kind, 4, rng.normal(size=(50, width)), rng.normal(size=50), rng.uniform(0, 2, size=50)
        ),
        table,
    )
    u = unit(rng.normal(size=(40, 16)))
    qid = rng.integers(49, size=40, dtype="u2")
    qp = np.array([0, 5, 21, 30, 40])
    reference = Reader(table, packet).score(u, qid, qp)
    session = Lexicon(table, packet)
    result = session.scores(packet, *session.kernel(u, qid, qp, kind))
    np.testing.assert_allclose(result, reference, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(rank(result), rank(reference))
    with pytest.raises(ValueError):
        session.verify(replace(packet, ptr=packet.ptr[:-1]))
    with pytest.raises(ValueError):
        session.kernel(u, qid, qp, "mean")


@pytest.mark.parametrize("level", [0, 1e-5, 0.02, 0.4])
def test_rank_certificate(level):
    rng = np.random.default_rng(74)
    y = rng.normal(size=(94, 109))
    y[0] = 0
    delta = rng.normal(size=y.shape) * level
    trial = Reference(y)
    idx, nums = trial.metrics(y + delta)
    a = rank(y)
    ok = np.all(np.sort(a[:, :8], axis=1) == np.sort(idx[:, :8], axis=1), axis=1)
    np.testing.assert_array_equal(nums[:, 5], ok)
    dist = delta.max(axis=1) - delta.min(axis=1)
    np.testing.assert_array_equal(nums[:, 8], dist < trial.gap)
    assert np.all(ok[(nums[:, 6:] != 0).any(axis=1)])
    assert np.all(nums[:, 7] <= nums[:, 8])
    assert np.all(nums[:, 6] <= nums[:, 8])
    assert nums[0, 6] == nums[0, 7] == nums[0, 8] == 0
