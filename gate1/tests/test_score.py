import numpy as np
import pytest
from accuracy import high_accuracy
from budget import Panel, encode_network
from grade import compare_methods, weights
from isolation import isolated
from record import Payload, grid, restore
from static import mean_record, position_controls


def task():
    n = 380
    rng = np.random.default_rng(108)
    x = grid(n, 6)
    y = rng.normal(size=(1, n, 6))
    return Panel("task-9-train", x, y, x, y, 1, n)


def novel():
    rng = np.random.default_rng(209)
    x = rng.normal(size=(56, 12, 6))
    y = rng.normal(size=x.shape)
    return Panel("novel-24", x, y, x, y, 12, 12)


@pytest.mark.parametrize("p", [novel(), task()])
def test_audit(p):
    rng = np.random.default_rng(88)
    s = p.spec("flow", 4, 10)
    params = {
        "a": rng.normal(size=(s.groups, 10, 10)) * 0.15,
        "b": rng.normal(size=(s.groups, 10, s.p)) * 0.25,
        "bias": rng.normal(size=(s.groups, 10)) * 0.2,
    }
    wire = encode_network(s, params, 4096)
    q = p.x if p.groups > 1 else None
    ref = high_accuracy(wire, q)
    z = restore(wire, q)
    if q is None:
        z = z[0]
    np.testing.assert_allclose(z, ref, rtol=1e-5, atol=2e-5)


def test_empty_directory_reader():
    p = task()
    wire = mean_record(p, 512)
    requests = [("Is Mary in the kitchen?", 30)]
    decoder = np.zeros((7, 25))
    result, answers, allowed = isolated(wire, decoder=decoder, requests=requests)
    assert len(answers) == 1 and "public.npy" not in allowed
    np.testing.assert_array_equal(result, restore(wire)[0])
    with pytest.raises(RuntimeError):
        isolated(wire, decoder=decoder, requests=requests, public=np.ones((2, 6)))
    p = novel()
    wire = mean_record(p, 2048)
    z, pred, allowed = isolated(wire, q=p.x)
    assert not pred and "requests.json" not in allowed
    np.testing.assert_array_equal(z, restore(wire, p.x))


def test_static_roundtrip():
    p = task()
    c = 220
    tab = {3: p.y[0, :8]}
    candidates = position_controls(p, c, tab)
    for name, wire in candidates.items():
        s = Payload(wire).spec
        kwargs = {"dictionary": tab[s.rank]} if name == "shared_vq" else {}
        y = restore(wire, **kwargs)
        assert len(wire) == c and np.isfinite(y).all() and y.shape == p.y.shape


def test_paired_draws_reselect_rivals():
    strata = np.array([0, 0, 1, 1, 1, 2])
    w = weights(strata, 547, 500)
    for t in (0, 1, 2):
        assert np.all(w[:, strata == t].sum(axis=1) == np.sum(strata == t))
    x = w[:, 0] / 2
    table = {"flow": np.ones_like(x) * 0.4, "a": x, "b": 1 - x}
    out = compare_methods("x", 100, "test", table, ["a", "b"], True, higher=False)
    assert out["upper"] > 0 and out["lower"] < 0
    assert np.isclose(out["gain_pp"], 10) and out["pass"] == 0
    assert out["best_same_draws"] < 500
