import numpy as np
import pytest

from src.carriers_fit import scalar
from src.compass import Packet, Shared, unit
from src.compass_fit import top8
from src.shelves import Envelope, read
from src.shelves_fit import compile_volume, local_scalar, winners
from src.widths import MENU, Alternative, Fit


def test_pricing_of_the_whole_volume():
    rng = np.random.default_rng(59)
    a, b = rng.normal(size=(2, 257, 883))
    a[6] = 0
    focus = top8(a)
    np.testing.assert_array_equal(winners(a), focus)
    out = np.concatenate(
        [
            local_scalar(a[:, i:j], b[:, i:j], focus, i)
            for i, j in [(0, 3), (3, 4), (4, 207), (207, 450), (450, 883)]
        ]
    )
    np.testing.assert_allclose(out, scalar(a, b, focus), rtol=0, atol=2e-15)
    with pytest.raises(ValueError):
        local_scalar(a, b, focus, -1)


def example():
    rng = np.random.default_rng(379)
    p = 16
    shared = Shared(
        unit(rng.normal(size=(31, p))).astype("<f2"), np.eye(p, dtype="<f4"), np.eye(p, dtype="<f4")
    )
    ptr = np.arange(0, 4801, 120)
    ids = rng.integers(31, size=ptr[-1], dtype="u2")
    values = rng.normal(size=(len(ids), p)).astype("<f2")
    probes = rng.normal(size=(48, p)).astype("<f2")
    return shared, values, ids, ptr, probes


def test_blocks_recover_single_global_solution():
    shared, v, ids, ptr, q = example()
    e = Envelope.make(shared, ids, ptr, limit=9)
    assert len(e.segments) == 5 and min(e.widths.values()) == 16
    actual, rows = compile_volume(e, sorted(MENU.values()), shared, q, v, ids, ptr)
    single = Fit(shared, v, ids, ptr, q)
    np.testing.assert_array_equal(rows, single.w.sample)
    assert len(actual) == 112
    for s, _, _, blob in single.candidates({(item, 16) for item in MENU.values()}):
        old = Packet.read(blob, shared)
        packet = read(actual[s], shared)
        for k in ("bias", "lam", "df", "ids", "ptr"):
            np.testing.assert_array_equal(getattr(old, k), getattr(packet, k))
        np.testing.assert_allclose(old.coef, packet.coef, atol=2e-15, rtol=0)


@pytest.mark.parametrize("kind", ["tilt", "max"])
def test_raw_table(kind):
    shared, v, ids, ptr, q = example()
    e = Envelope.make(shared, ids, ptr, limit=12)
    spec = Alternative(kind, 16, "raw", "flat", False)
    packed, _ = compile_volume(e, [spec], shared, q, v, ids, ptr)
    a = read(packed[spec], shared)
    assert len(packed[spec]) == e.fixed
    assert a.coef.shape == (40, 0) and np.all(a.bias == 0) and np.all(a.lam == 1)
    assert a.mode == kind
    with pytest.raises(ValueError):
        compile_volume(e, [spec], shared, q, v[:-1], ids, ptr)
