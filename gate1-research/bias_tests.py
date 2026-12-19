"""Light tests of continuous correction. No local model downloads."""

from types import SimpleNamespace

import bias_model
import numpy as np
from qa_head import norm


def toy():
    rng = np.random.default_rng(411)
    v = rng.normal(size=(1065, 8)).astype("f4")
    p = dict(center=np.zeros(8), inverse=np.eye(8), position=np.zeros((128, 8)))
    return (
        SimpleNamespace(model=None, vec=v, dict=norm(v)),
        p,
        rng.normal(size=(130, 8)).astype("f4"),
    )


def test_bias_soft_projection_excludes_control_symbols():
    reader, p, h = toy()
    got = bias_model.soft_image(norm(h), reader, beta=0.0)
    assert got.shape == h.shape
    np.testing.assert_allclose(got, np.tile(reader.vec[999:].mean(0), (len(h), 1)), atol=2.0e-6)
    assert np.isfinite(bias_model.soft_image(norm(h), reader, beta=1.0e4)).all()


def test_identity_projection_has_zero_correction(monkeypatch):
    reader, p, h = toy()
    monkeypatch.setattr(bias_model, "context", lambda m, x: x)
    got = bias_model.corrected(h, reader, p, beta=32.0, alpha=0.25)
    np.testing.assert_allclose(got, norm(h), atol=1.0e-6)


def test_zero_gain_preserves_base_across_windows(monkeypatch):
    reader, p, h = toy()
    monkeypatch.setattr(bias_model, "context", lambda m, x: -x)
    got = bias_model.corrected(h, reader, p, beta=32.0, alpha=0.0)
    np.testing.assert_allclose(got, norm(h), atol=1.0e-6)
    out = bias_model.corrected(h, reader, p, beta=32.0, alpha=0.25)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1.0e-6)
    assert np.linalg.norm(got - out) > 0.1
