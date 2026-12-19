import numpy as np
import pytest

from src.guten import Shelf
from src.guten_session import blank
from src.guten_terms import Dictionary
from src.pool import METHODS
from src.pool_model import observations
from src.pool_rank import lexical, single


@pytest.mark.parametrize("kind", METHODS)
def test_feature_separation(kind):
    s = Shelf.build(["blue rose " + "red " * (7 * i + 2) + "leaf" for i in range(32)])
    d = Dictionary.build(s)
    terms = lexical(s, d, ["rose?", "Why did the leaf turn red?"])
    rng = np.random.default_rng(METHODS.index(kind))
    a, _ = single(
        s,
        terms,
        dict(child=rng.normal(size=(len(s.lo), 384)), passage=rng.normal(size=(32, 384))),
        rng.normal(size=(2, 384)),
    )
    dummy = blank(a)
    for k in ("initial", "read"):
        x = observations(a | dummy, kind, k)
        new = {key: np.copy(arr) for key, arr in dummy.items()}
        new["reply_margin"][0, 0] = 18
        new["starts"][0, 0, 0, 2] = 0.5
        new["other"][0, 0, 3] = 2
        y = observations(a | new, kind, k)
        mask = np.any(y.x != x.x, axis=2)
        assert any("dense" in u for u in x.names)
        assert mask.sum() == (k == "read") and mask[0, 0] == (k == "read")
        if k == "initial":
            assert x.x.shape == (2, 32, 56)
            assert np.array_equal(x.x, observations(a, kind, k).x)
        else:
            assert y.x[0, 0, x.names.index("margin")] == 18
        assert np.array_equal(
            observations({key: z[:1] for key, z in (a | dummy).items()}, kind, k).x[0], x.x[0]
        )
