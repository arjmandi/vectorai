"""Reproduce the adaptive operator signs with no access to the writer's coordinates."""

from itertools import combinations

import angular_wire
import numpy as np
import pytest
from modifier_wire import ADVERBS, AUXILIARY, STYLES, best, header, pairs, read, tag, write
from qa_wire import HEADER
from test_pool import break_bytes
from test_relation import inputs
from turn_wire import finish


def test_lists_match_proposed_scope():
    import scope_census
    import scope_inventory

    assert ADVERBS == scope_census.ADVERBS
    assert AUXILIARY == scope_inventory.AUXILIARY


def test_counts():
    rng = np.random.default_rng(42)
    for _ in range(10):
        keep = rng.uniform(size=(20, 50)) < 0.44
        kind = rng.integers(0, 6, size=keep.shape)
        exact = sum(
            kind[i, a] != kind[i, b]
            for i, m in enumerate(keep)
            for a, b in combinations(np.flatnonzero(m), 2)
        )
        assert pairs(keep, kind) == exact


def test_intra_class_contrast():
    t = np.array([[[1000, 1000], [-1000, 900], [-900, -900]]])
    live = np.ones_like(t[:, :, 0], bool)
    k = np.array([[1, 2, 2]])
    aux = np.array([[0, 1, 1]])
    h = np.array([[17, 9, 2]])
    s = np.zeros((1, 2), dtype="i1")
    for mode in STYLES:
        assert best(0, t, live, k, aux, h, s, mode)[-2:] == (0, 0)
        assert best(0, t, live, np.ones_like(k), aux, h, s, mode) is None


@pytest.mark.parametrize("cap,n", [(110, 0), (110, 8), (110, 24), (180, 64)])
@pytest.mark.parametrize("mode", STYLES)
def test_independent_record(cap, n, mode):
    p, g, x = inputs(56)
    old, _ = angular_wire.write(
        p, g, x, cap, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=128
    )
    idx = np.arange(int(p["groups"].max()) + 1)
    bank = np.column_stack([idx % 7, idx % 3 == 0])
    before = angular_wire.read(old, p)
    buf, receipt = write(old, p, bank, x, n, mode)
    assert len(buf) == len(old) == cap
    assert receipt["initial"] >= receipt["conflicts"] >= 0
    for key in ("field", "prior", "single"):
        for soft in (False, True):
            packet = tag(buf, key, soft)
            result, info = read(packet, p, bank)
            assert result["method"] == key and result["soft"] == soft
            assert np.array_equal(result["g"], before["g"])
            assert receipt == info and len(info["tasks"]) + info["unused"] == n
            assert np.count_nonzero(result["signs"]) + info["unused"] == np.count_nonzero(
                before["signs"]
            )
            if not n:
                assert old[32:] == packet[32:]
                assert np.array_equal(result["log_likelihood"], before["log_likelihood"])
    for damaged in break_bytes(buf):
        with pytest.raises(ValueError):
            header(damaged)
    f = list(HEADER.unpack_from(buf))
    f[11] = 999
    with pytest.raises(ValueError):
        header(finish(f, buf[32 : 32 + f[7]]))


def test_unused_charge_and_corruption():
    p, g, x = inputs(56)
    old, _ = angular_wire.write(
        p, g, x, 120, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=128
    )
    bank = np.zeros((int(p["groups"].max()) + 1, 2), int)
    buf, receipt = write(old, p, bank, x, 8, "frequency")
    assert receipt["unused"] == 8 and buf[-1] == 0
    f = list(HEADER.unpack_from(buf))
    bad = finish(f, buf[32:-1] + b"\x01")
    with pytest.raises(ValueError, match="Nonzero unused"):
        read(bad, p, bank)
