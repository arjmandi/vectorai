import json

import numpy as np
import pytest
from machine.profiles import FILE, METRICS, PROFILES, WEIGHTS, load, profile


def test_catalogue():
    assert len(PROFILES) == 10
    assert len(np.unique(WEIGHTS, axis=0)) == len(PROFILES)
    np.testing.assert_allclose(WEIGHTS.sum(axis=1), 1)
    rng = np.random.default_rng(763)
    x = rng.random((3, len(METRICS)))
    for i, k in enumerate(PROFILES):
        p = profile(k)
        assert i == p.index
        values = dict(zip(METRICS, x.T, strict=True))
        np.testing.assert_allclose(p.loss(values), x @ WEIGHTS[i])
        with pytest.raises(ValueError):
            p.loss({})
        with pytest.raises(ValueError):
            p.loss({key: np.nan for key in p.weights})


def test_invalid_catalogue(tmp_path):
    with pytest.raises(ValueError):
        profile("invented")
    doc = json.loads(FILE.read_text())
    path = tmp_path / "profiles.json"
    for weights in ({"misspelled": 100}, {"state": 10}, {"state": 110, "facts": -10}):
        doc[0]["weights"] = weights
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            load(path)
