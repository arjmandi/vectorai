import numpy as np
import pytest

from src.bend import DIM, ORDER, PIECES, RANK, weights
from src.bend_reader import matrix
from src.cone import TRIALS, build
from src.cone_reader import check, controls, matrix11, point


def sample(n=7, m=80):
    rng = np.random.default_rng(1168)
    basis = np.stack([np.linalg.qr(rng.normal(size=(DIM, RANK)))[0].T for _ in range(n)]).astype(
        "f"
    )
    q = rng.normal(size=(n, PIECES, ORDER, RANK)) * 0.3 ** np.arange(1, RANK + 1)
    q[..., 0] += 1
    err = np.full(q.shape[:-1] + (1,), 1e-6)
    ctrl = np.concatenate([q, err], axis=-1)
    unit = rng.standard_normal((n, 11, DIM)).astype("f")
    t = np.r_[np.linspace(0, 4, 9), rng.uniform(0, 4, m - 9)]
    z = rng.normal(size=(m, DIM))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    j = np.minimum((t * 2).astype(int), 7)
    a = np.einsum("md,nmdk->mnk", weights(t * 2 - j), q[:, j])
    raw = np.einsum("mnk,nkd,md->mn", a, basis, z) / np.linalg.norm(a, axis=2)
    return basis, ctrl, t, z, raw, unit


@pytest.mark.parametrize("k,p", TRIALS)
def test_result(k, p):
    b, c, t, z, raw, _ = sample()
    rec = build(b, c, k, p)
    ans, audit = check(t, z, rec, raw)
    assert not audit["first_loss"].any() and not audit["final_loss"].any()
    assert audit["excess"].max() == 0
    assert (ans[:, 2] == 1).all()
    np.testing.assert_array_equal(ans[:, 0], raw.argmax(1))
    for i in [0, 1, -1, 17]:
        np.testing.assert_array_equal(point(t[[i]], z[[i]], rec)[0], ans[i])


def test_matrix():
    b, c, t, z, raw, unit = sample()
    out = controls((b, c), unit)
    np.testing.assert_array_equal(out["matrix"](t, z), out["compiled"](t, z))
    np.testing.assert_array_equal(matrix11(t, z, unit), matrix(t, z, unit).argmax(1))
    np.testing.assert_array_equal(raw.argmax(1), out["bend"](t, z)[:, 0])


def test_all_ambiguous():
    b, c, t, z, raw, _ = sample()
    rec = build(b, c, 3, 6)
    # Force both levels to abstain. No early decision and no free re-use of the first directions.
    rec.panel[:, :, -1] = 4
    rec.control[:, :, :, -1] = 10
    ans, d = check(t, z, rec, raw)
    assert (ans[:, 0] == -1).all() and (ans[:, 1:3] == rec.n).all()
    assert (ans[:, 3] == (rec.k + RANK) * rec.n).all() and (d["excess"] == 0).all()


def test_explicit_abstention():
    b, c, t, z, raw, _ = sample(n=2)
    b[1] = b[0]
    c[1] = c[0]
    ans, d = check(t, z, build(b, c, 2, 4), np.repeat(raw[:, :1], 2, axis=1))
    assert np.all(ans[:, 0] == -1) and not d["final_loss"].any()


def test_shape_and_domain():
    b, c, t, z, _, unit = sample()
    rec = build(b, c, 3, 4)
    for a, d in [(t + 1, z), (t - 1, z), (t, z * 0.5), (t[:-1], z), (t * float("nan"), z)]:
        with pytest.raises(ValueError):
            point(a, d, rec)
    with pytest.raises(ValueError):
        matrix11(t, z, unit[:, :10])
    rec.panel[0, 0, -1] = -1
    with pytest.raises(ValueError):
        point(t, z, rec)
