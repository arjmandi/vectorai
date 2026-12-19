import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


@pytest.mark.parametrize("method", ["state", "two", "slope"])
@pytest.mark.parametrize("n", [1, 6, 40, 384])
def test_closed_form(n, method):
    from src.spine_law import fit as reference
    from src.spine_state import fit, normalize

    rng = np.random.default_rng(9987 + n)
    z = rng.normal(size=(11, n, 12)).astype("f")
    z[:, :, 3] = 0.0
    z[:, 0, :] = 0.0
    states = [mx.array(t) for t in z]
    norm = z / np.sqrt(np.mean(z**2, axis=-1, keepdims=True) + 1e-6)
    coeff = reference(norm, 6, 4, method)
    path = fit(states, 6, 4, method)
    inputs = path.inputs(states[6], states[2])
    np.testing.assert_allclose(np.asarray(normalize(states[6])), norm[6], atol=2e-6)
    for i, c in enumerate(coeff):
        expected = norm[6] + norm[6] * c[0] + np.asarray(inputs[1]) * c[1] + c[2]
        np.testing.assert_allclose(np.asarray(path.predict(6 + i, inputs)), expected, atol=3e-5)
    width = 2 if method == "state" else 3
    assert path.size == 4 * width * 4 * 12
    with pytest.raises(ValueError):
        path.predict(11, inputs)
    with pytest.raises(ValueError):
        fit(states, 6, 8, method)


@pytest.mark.parametrize("chunk", [1, 23, 148])
def test_record(chunk):
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_reader import internal_query, prefill, sample_positions, tokens
    from src.orbit_fit import rotate
    from src.spine_state import probes, record

    mx.random.seed(12311)
    model = synthetic(32)
    ids = [2 * i + 1 for i in range(75)]
    pos = sample_positions(75, 21)
    mem, state = record(model, ids, 21, chunk)
    full = prefill(model, ids, chunk)
    h = model.model.embed_tokens(tokens(ids))
    for b, f, s, layer in zip(mem, full, state, model.layers, strict=True):
        np.testing.assert_allclose(np.asarray(b.value), np.asarray(f.value), atol=3e-5)
        np.testing.assert_allclose(np.asarray(b.key), np.asarray(f.key), atol=3e-5)
        np.testing.assert_allclose(np.asarray(s), np.asarray(h)[0, pos], atol=3e-5)
        q = rotate(probes(layer, s), pos)
        ref = np.asarray(internal_query(layer, h, 0))[:, pos]
        np.testing.assert_allclose(np.asarray(q), ref, atol=3e-5)
        h = layer(h, "causal", None)
