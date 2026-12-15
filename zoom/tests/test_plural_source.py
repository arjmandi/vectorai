import numpy as np
import pytest

from src.absence import Request
from src.plural import prepare
from src.rates_view import View


def test_repeated_offset():
    # The second and third pieces share a single original character.
    example = Request("X", "P본", "Which?")
    scores = np.asarray([[5.0, -20.0], [0.0, -9.0], [0.0, 6.0]], "f")
    loc = np.asarray([0, 1, 1])
    q = View(scores, np.asarray([0, 3], "i"), loc, loc + 1)
    menu = prepare([example], q, 0.0)
    assert menu.options == (((0, 2),),)
    assert np.all(menu.fixed == 0)
    scores[1, 1] = 1.0
    with pytest.raises(ValueError):
        prepare([example], View(scores, q.ptr, loc, loc + 1), 0.0)
