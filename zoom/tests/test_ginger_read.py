import numpy as np

from src.caraway_scope import Scope
from src.ginger import Source
from src.ginger_read import candidates


def test_independent_inputs():
    s = Source.make(
        dict(
            id=9,
            title="A",
            question="Who did not return?",
            plaintext="Jane did not return. Bob did.  ",
            ranges=[(0, 20), (21, 29)],
        )
    )
    d = candidates([s, s])
    assert np.array_equal(d["ptr"], [0, 2, 4]) and np.array_equal(d["page_ptr"], [0, 6, 12])
    assert np.array_equal(d["x"][:2], d["x"][2:])
    assert np.array_equal(d["point"][:2], d["point"][2:])
    assert Scope.make(d["bits"][:6]).close(1, 2) == (0, 4)
    assert np.all(d["x"][:, d["keys"].tolist().index("top")] == 1)
