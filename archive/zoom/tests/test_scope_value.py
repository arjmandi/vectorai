from types import SimpleNamespace

import numpy as np

from src.response_audit import BINS, CAP
from src.scope_pair_teacher import Layout, Raw, blind
from src.scope_value import FUNCS, STORED, build, exchange, local_read, pooled


def fixture():
    rng = np.random.default_rng(632104)
    d = 32

    def raw(n):
        return Raw(
            rng.normal(size=(sum(n), d)), rng.normal(size=(sum(n), d)), np.r_[0, np.cumsum(n)]
        )

    docs = [raw([2, 4, 3, 7]), raw([4, 3, 5, 8])]
    layout = Layout.queries(np.r_[0, np.cumsum(rng.integers(1, 7, 20))])
    q = rng.normal(size=(layout.plain, d))
    owner = np.array([0, 2, 1, 1, 0])
    store = {
        key.split("@")[0]: [
            SimpleNamespace(k=x.k[:4], b=np.arange(4, dtype="d") * 0.25, v=x.v[:4]) for x in docs
        ]
        for key in STORED
    }
    bank = {key.split("@")[1]: np.exp(-np.linspace(0, CAP, BINS)) for key in STORED}
    return q, layout, docs, owner, store, bank


def test_new_context_agrees_with_a_physical_exchange_on_every_row():
    q, layout, docs, where, _, _ = fixture()
    n = layout.plain
    ptr = layout.positions[: layout.n + 1]
    direct = blind(q, n, docs)
    focus = local_read(q, docs, where, ptr, False)
    count = np.stack([np.diff(x.ptr)[np.repeat(where, np.diff(ptr))] for x in docs])
    y, share, low = exchange(direct, focus, np.array(list(map(len, docs))), count)
    assert 0 < share < 1 and low > 0
    for i, slot in enumerate(where):
        sl = slice(*ptr[i : i + 2])
        mixed = []
        for a, b in (docs, docs[::-1]):
            u, v = a.ptr[slot : slot + 2]
            s, t = b.ptr[slot : slot + 2]

            def pieces(x, z, u=u, v=v, s=s, t=t):
                return np.concatenate([x[:u], z[s:t], x[v:]])

            k = pieces(a.k, b.k)
            val = pieces(a.v, b.v)
            mixed.append(Raw(k, val, np.array([0, 1, len(k)])))
        exact = blind(q[sl], len(q[sl]), mixed)
        assert np.allclose(exact.y, y.y[:, 2:, sl], atol=2e-13, rtol=0)
        assert np.allclose(exact.z, y.z[:, 2:, sl], atol=2e-13, rtol=0)


def test_second_summation_and_frozen_source_controls():
    args = fixture()
    x, a = build(*args)
    y, b = build(*args, True)
    assert np.max(abs(x - y)) < 1e-12
    assert a["products"] == b["products"]
    assert x.shape == (len(FUNCS), 2, 5, 2, 32)
    assert np.array_equal(x[4], np.broadcast_to(x[4, :, :1], x[4].shape))
    assert (
        np.max(
            abs(
                (x[2, :, :, 0] - x[2, :, :, 1])
                - ((x[0, :, :, 0] - x[0, :, :, 1]) - (x[1, :, :, 0] - x[1, :, :, 1])) / 2
            )
        )
        < 1e-14
    )
    assert np.array_equal(x[6, :, :, 0], x[6, :, :, 1])
    q, layout, docs, where, store, bank = args
    change = where[::-1].copy()
    change[0] = 3
    z, _ = build(q, layout, docs, change, store, bank)
    for k in ("exact", "query", "uniform", *STORED):
        assert np.array_equal(x[FUNCS.index(k)], z[FUNCS.index(k)])
    assert not np.array_equal(x[3], z[3])


def test_row_weight_does_not_depend_on_answer_suffixes():
    q, layout, _, _, _, _ = fixture()
    ptr = layout.positions[: layout.n + 1]
    out = pooled(np.broadcast_to(q, (2, 2, *q.shape)), ptr)
    assert out.shape == (2, 5, 2, 32)
    for i in range(5):
        assert np.allclose(out[1, i, 0], q[slice(*ptr[i : i + 2])].mean(0))
