from dataclasses import asdict

import numpy as np
import pytest

from src.conduit import DIM, uncertainty
from src.conduit_input import Quote
from src.dividend import Context
from src.pointer import anchors


def source(n=17):
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(8 * n, 47, 3)).astype("f2")
    rank = rng.integers(0, 8, n)
    packet = anchors(raw)
    y = dict(
        lengths=np.full((n, 8), 47),
        prior=rng.normal(size=(n, 8)),
        question=np.full(n, 11),
        lead=np.full(n, 10),
        initial=np.full((n, 8), 12),
        last=np.full((n, 8), 14),
        head=packet.reshape(n, 8, 6),
    )
    context = Context.make(y, rng.normal(size=(n, 8, 16)), rng.normal(size=(n, 8, 75)))
    extra = uncertainty(raw, y["lengths"].ravel(), packet)
    return context, rank, dict(pointer=np.tile(np.arange(8), n), packet=packet, extra=extra)


@pytest.mark.parametrize("n", [1, 11, 101])
def test_one_address(n):
    c, j, a = source(n)
    sizes = c.y["lengths"]
    full = Quote.load(a, sizes, True)
    with pytest.raises(ValueError):
        Quote.load(a, sizes)
    q = Quote.load(asdict(full.restrict(j)), sizes)
    access, x = q.observe(c, j, True)
    np.testing.assert_array_equal(x["span"][:, :90], x["simple"])
    np.testing.assert_array_equal(x["span"][:, 90:], a["extra"].reshape(n, 8, DIM)[np.arange(n), j])
    assert tuple(q.observe(c, j, False)[1]) == ("simple",)
    with pytest.raises(ValueError):
        access(np.arange(n), j)
    with pytest.raises(ValueError):
        q.observe(c, (j + 1) % 8, False)
    with pytest.raises(ValueError):
        full.observe(c, j, True)
    with pytest.raises(ValueError):
        full.restrict(j - 10)


@pytest.mark.parametrize("what", ["pointer", "packet", "entropy", "mass", "width", "second", "nan"])
def test_tamper(what):
    c, j, a = source()
    if what == "pointer":
        a["pointer"][1] = 0
    elif what == "packet":
        a["packet"][0, 1] = 48
    elif what == "width":
        a["extra"] = a["extra"][:, :3]
    elif what == "second":
        a["alts"] = a["packet"]
    else:
        a["extra"][0, 1 if what == "entropy" else 0] = {"entropy": 111, "mass": 3, "nan": np.nan}[
            what
        ]
    with pytest.raises(ValueError):
        Quote.load(a, c.y["lengths"], True)
