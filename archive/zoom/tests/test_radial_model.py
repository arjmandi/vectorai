import numpy as np
import pytest

from src.guten import Shelf
from src.guten_session import blank
from src.guten_terms import Dictionary
from src.radial_model import observations
from src.radial_rank import METHODS, inputs, panels


@pytest.mark.parametrize("kind", METHODS)
def test_what_a_row_can_see(kind):
    s = Shelf.build(["blue rose " + "red " * (7 * i + 2) + "leaf" for i in range(32)])
    d = Dictionary.build(s)
    v, p = inputs(s, d, ["rose?", "Why did the leaf turn red?"])
    from src.radial import FLAT, WAVE

    v.update(static=v["bm25"], local=v["small"])
    for k in FLAT + WAVE:
        v[k] = v["small"]
        p[k] = p["field"]
    plans, _ = panels(s, v, p)
    a = plans[kind]
    v = blank(a)
    for k in ("initial", "read"):
        x = observations(a | v, kind, k)
        new = {key: np.copy(arr) for key, arr in v.items()}
        new["reply_margin"][0, 0] = 18
        new["starts"][0, 0, 0, 2] = 0.5
        new["other"][0, 0, 3] = 2
        y = observations(a | new, kind, k)
        mask = np.any(y.x != x.x, axis=2)
        assert not any("dense" in u for u in x.names)
        assert mask.sum() == (k == "read") and mask[0, 0] == (k == "read")
        if k == "initial":
            assert np.array_equal(x.x, observations(a, kind, k).x)
        else:
            assert x.names[x.names.index("margin")] == "margin"
            assert y.x[0, 0, x.names.index("margin")] == 18
        assert np.array_equal(
            observations({key: z[:1] for key, z in (a | v).items()}, kind, k).x[0], x.x[0]
        )
