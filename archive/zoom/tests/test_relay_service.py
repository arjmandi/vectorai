from types import SimpleNamespace

import numpy as np
import pytest

from src import clerk
from src.enumeration import Request
from src.graft import pair
from src.relay_service import HOME, FullTable, dispatch, path, single, storage
from src.tally_choice import Decision


def test_output_boundary():
    reader = SimpleNamespace(HOME=clerk.HOME)
    for a, b in [(0, False), (1, True), (-1, True), (4, False)]:
        with pytest.raises(ValueError):
            path(a, "teacher12", b)
    with pytest.raises(ValueError):
        path(1, "unknown", False)
    with storage(reader):
        assert reader.HOME == HOME
        with pytest.raises(ValueError), storage(reader):
            pass
    assert reader.HOME == clerk.HOME
    assert path(0, "teacher12", True).parent == HOME / "pilot"
    assert path(1, "teacher12").parent == HOME / "test"


def test_dispatch_restored_on_exception():
    a, b = clerk.refined, clerk.combine
    with pytest.raises(RuntimeError), dispatch():
        assert clerk.refined is single and clerk.combine is not b
        with dispatch():
            pass
    assert clerk.refined is a and clerk.combine is b


@pytest.mark.parametrize("seed", range(35))
@pytest.mark.parametrize("depth", [4, 8, 12])
def test_reader_equivalence(seed, depth):
    rng = np.random.default_rng(seed)
    words = ("New", "York", "a", "New-York", "and", "the", "New", "York", "Bay", "n.", "Bay") * (
        1 + seed % 5
    )
    x = Request(("where", "now"), words)
    q = rng.normal(size=(len(words), 2)) * ((seed % 4) + 1)
    if not seed:
        q.fill(-30)
    h = rng.normal(size=4)
    d = Decision(depth, 4, 0.75, 1.5, 1.0, 0.0, 2.0, 0.45)
    expected = clerk.refined(x, (q, h), d)
    with dispatch():
        assert clerk.refined(x, (q, h), d) == expected
    clerk.validate(x, expected)
    raw = clerk.raw((q, h), d)
    a, old = d.menu(x, raw)
    b, new = FullTable(d).menu(x, raw)
    np.testing.assert_array_equal(a.spans, b.spans)
    np.testing.assert_allclose(a.conditional, b.conditional, atol=2e-9, rtol=0)
    np.testing.assert_array_equal(old, new)
    first = clerk.short(x, (q, h))
    orig = pair(x, first, d, raw)
    changed = pair(x, first, FullTable(d), raw)
    assert changed.menu.names == orig.menu.names and changed.menu.addresses == orig.menu.addresses
    np.testing.assert_allclose(orig.examples, changed.examples, atol=1e-6, rtol=0)
    np.testing.assert_allclose(orig.empty, changed.empty, atol=1e-6, rtol=0)
