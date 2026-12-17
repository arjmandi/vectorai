import numpy as np
import pytest

from src.capacity import CONTROL, EXTRA, ROUTES, VOTES, Batches, Meter, fixed, opening, run
from src.capacity_audit import Audit, sort_events
from src.overtake import PREMIUMS
from src.tilt import weights
from src.trail import Access
from tests.test_accord import fixture


@pytest.mark.parametrize("seed", range(6))
def test_three_schedules(seed):
    base, raw, _, _ = fixture(seed)
    n = base.n
    auditor = Audit(base, raw)
    j = base.p.argmax(1)
    rng = np.random.default_rng(seed)
    pred = {k: rng.uniform(0.005, 0.5, n) for k in ("gain", "harm", "short")}
    first = opening(base.p, weights(base.locator, 2, 8), j, pred)
    for route, (which, _) in ROUTES.items():
        size = (0, 1, 7, 17, 28, 5)[seed]
        budget = (16, 16, 15, 12, 8, 0)[seed]
        queue = Batches.make(n, budget, size)
        priority = np.ones(n) * 0.01 if seed in (0, 2) else first[which]
        _, expected = auditor.get(priority, route, queue, VOTES)
        for parallel in (True, False):
            gate = Meter(raw)
            answers = run(base, gate, j, priority, route, queue, parallel=parallel)
            for k, answer in answers.items():
                gate.confirm(answer.act)
                assert np.array_equal(expected[k].act.trace, answer.act.trace)
                assert np.array_equal(expected[k].code, answer.code)
            if not parallel:
                assert len(gate.rounds) == max(queue.limits)


@pytest.mark.parametrize("seed", range(3))
def test_fixed(seed):
    base, raw, _, _ = fixture(seed)
    auditor = Audit(base, raw)
    keys = set()
    for u, v in PREMIUMS:
        endpoint = Access(raw)
        saved = {}
        for name, c in fixed(base, u, v, endpoint):
            assert name not in keys and CONTROL[name][3] == endpoint.round
            saved[name] = c
            keys.add(name)
        auditor.verify_fixed(u, v, EXTRA, saved)
    assert keys == set(CONTROL) and len(keys) == 384


@pytest.mark.parametrize("n", [1, 2, 5, 8, 9, 16, 47, 83, 251])
def test_priority_ties_and_bounds(n):
    rng = np.random.default_rng(n)
    for size in (0, 5, 16):
        for budget in (0, 1, 8, 15, 16):
            schedule = Batches.make(n, budget, size)
            q = np.minimum.accumulate(rng.integers(1, 6, (n, 8)), axis=1)
            _, wanted = sort_events(q, schedule)
            depth = np.zeros(n, int)
            left = schedule.limits.copy()
            while left.sum():
                i = schedule.advance(q[np.arange(n), np.minimum(depth, 7)], depth, left, True)
                assert len(i) > 0
                depth[i] += 1
                left -= np.bincount(schedule.group[i], minlength=len(left))
                assert (depth <= wanted).all()
            assert np.array_equal(wanted, depth)


def test_refuse_duplicate():
    v = Meter(fixture(1)[1])
    i, j = np.array([0]), np.array([2])
    v(i, j)
    with pytest.raises(ValueError):
        v(i, j)
    with pytest.raises(ValueError):
        v(np.array([1, 1]), np.array([0, 2]))
    with pytest.raises(ValueError):
        sort_events(np.broadcast_to(np.arange(8), (7, 8)), Batches.make(7))
    with pytest.raises(ValueError):
        Batches.make(4, 17)
