import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from src.response_full import exact, max_gap, mean, summary


@pytest.mark.parametrize("block", [1, 6, 64, 96])
@pytest.mark.parametrize("normalize_first", [False, True])
def test_direct_comparison(block, normalize_first):
    rng = np.random.default_rng(9074)
    q = rng.normal(size=(129, 32))
    k = rng.normal(size=(109, 32))
    v = rng.normal(size=(109, 37))
    q[[0, 88]] *= 1600
    z = q @ k.T / np.sqrt(32.0)
    y, p = exact(q, k, v, block, normalize_first)
    np.testing.assert_allclose(y, softmax(z, axis=1) @ v, rtol=0, atol=2e-12)
    np.testing.assert_allclose(p, logsumexp(z, axis=1) - np.log(109), rtol=0, atol=4e-12)


def test_token_census_and_repeated_query():
    rng = np.random.default_rng(51045)
    q, k, v = rng.normal(size=(3, 92, 32))
    ptr = np.array([0, 5, 45, 92])
    base, *x = summary(q, q, k, v, ptr, ptr, 64, False)
    alt, *y = summary(q, q, k, v, ptr, ptr, 96, True)
    for a, b in zip(x, y, strict=True):
        assert max_gap(a, b) < 1e-13
    np.testing.assert_array_equal(base["question"], base["paragraph"])
    np.testing.assert_allclose(base["paragraph"], alt["question"], atol=1e-13)
    np.testing.assert_allclose(base["mass"], np.add.reduceat(x[-1], ptr[:-1]), atol=1e-13)
    with pytest.raises(ValueError):
        mean(q, ptr + 1)


def test_private_file_integrity(tmp_path, monkeypatch):
    from experiments import response_full_run as live

    rng = np.random.default_rng(411)
    doc = {k: rng.normal(size=(38, 384)).astype("f2") for k in "qkv"}
    monkeypatch.setattr(live, "HOME_FULL", tmp_path)
    monkeypatch.setattr(live, "read_doc", lambda b, k: doc[k])
    live.measure(24, 0, doc["q"][:4], np.array([0, 5, 38]), np.array([0, 2, 4]), "fixed")
    item, data = live.open_result(24, 0, "fixed")
    assert len(item["sha"]) == 64 and len(data) == 8
    with live.files(24, 0)[0].open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError):
        live.open_result(24, 0, "fixed")
