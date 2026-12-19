from itertools import permutations

import numpy as np
import pytest

from src.beacon_field import SIZE
from src.capacity import Batches, Meter
from src.capacity_audit import Audit, priorities
from src.release import STUDIES, allocate, certificate, execute, guaranteed, optimistic
from tests.test_accord import fixture


def test_greedy_maximum_for_every_threshold():
    rng = np.random.default_rng(77)
    for k in range(7):
        p = rng.integers(1, 100, 8) / 1000
        paid = rng.random(8)
        paid[k:] = 0
        cap = 0.07 if k % 2 else 1.0
        positive = rng.integers(0, 40, 8) / 100
        positive[:k] = 0
        missing = 0.1
        high = optimistic(
            p[None], np.array([missing]), paid[None], np.array([cap]), np.array([k]), positive[None]
        )[0]
        record = []
        for seq in permutations(range(k + 1, 8)):
            pending = p.copy()
            pending[: k + 1] = 0
            values = [cap]
            for j in seq:
                d = (missing + pending.cumsum()[-1]) + paid.cumsum()[-1]
                values.append(min(values[-1], positive[j] / d))
                pending[j] = 0
            record.append(values)
        np.testing.assert_array_equal(np.max(record, axis=0), high[: 8 - k])
        assert np.isneginf(high[8 - k :]).all()


def test_rank_order_and_intervals():
    rng = np.random.default_rng(13)
    for n in (1, 3, 7, 23, 120):
        for _ in range(40):
            budget = int(rng.integers(1, n + 1))
            ranks = np.minimum.accumulate(rng.integers(1, 14, (n, 8)), axis=1).astype(float)
            z = allocate(ranks, budget)
            i, _ = guaranteed(ranks, budget)
            assert np.array_equal(i, np.flatnonzero(z))
            alt = np.minimum.accumulate(ranks - rng.integers(0, 3, (n, 8)), axis=1)
            alt[:, 0] = ranks[:, 0]
            assert (allocate(alt, budget)[i] > 0).all()
            # Deliberately bad schedule, including choices that a real policy would not make.
            purchased = rng.choice(n, budget, replace=False)
            depth = np.zeros(n, int)
            depth[purchased] = 1
            acquired = np.where(np.arange(8) < depth[:, None], ranks, -np.inf)
            head = ranks[np.arange(n), depth]
            count, repair, high = certificate(acquired, head, depth, budget)
            distance = np.maximum(z - depth, 0).sum()
            assert len(repair) <= distance <= high
            assert np.isin(np.flatnonzero(z > depth), repair).all()
            if not len(repair):
                np.testing.assert_array_equal(count, z)


@pytest.mark.parametrize("seed", range(6))
def test_exact_and_repaired_queues(seed):
    base, raw, _, _ = fixture(seed)
    n = base.n
    auditor = Audit(base, raw)
    j = base.p.argmax(1)
    rng = np.random.default_rng(seed)
    price = rng.choice([0.001, 0.01, 0.1], n) if seed % 2 else np.full(n, 0.01)
    truth = priorities(price, auditor.path.bids, "primary")
    batch = Batches.make(n, 16 if seed < 4 else 8)
    expected = auditor.get(price, "primary", batch, ["protected"])[1]["protected"]

    def confirm(i, choice, rank, mask, high):
        m = SIZE[mask[i]]
        assert np.array_equal(auditor.path.order[i, m], choice)
        np.testing.assert_allclose(truth[i, m], rank[i], atol=1e-14, rtol=0)
        if high is not None:
            for d in range(8):
                selected = i[m + d < 8]
                assert (
                    truth[selected, SIZE[mask[selected]] + d] <= high[selected, d] + 1e-14
                ).all()

    for mode in STUDIES:
        gate = Meter(raw)
        z = execute(base, gate, j, price, int(batch.limits[0]), mode, confirm)
        gate.confirm(z.charged)
        for k in ("mask", "trace", "billed"):
            np.testing.assert_array_equal(getattr(z.final.act, k), getattr(expected.act, k))
        np.testing.assert_array_equal(z.final.code, expected.code)
        dist = np.maximum(0, SIZE[z.final.act.mask].astype(int) - SIZE[z.early.act.mask]).sum()
        assert z.lower <= dist <= z.upper
        assert dist <= sum(gate.rounds[z.initial :]) <= z.max_extra <= 7 * z.lower
        assert len(gate.rounds) <= z.initial + 7
        assert (z.lower == 0) == (dist == 0)
        if mode in ("bound", "length"):
            np.testing.assert_array_equal(z.early.code, expected.code)
            assert len(gate.rounds) == z.initial
        if mode.endswith("8"):
            assert z.initial <= 8
