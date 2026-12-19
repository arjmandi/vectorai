import numpy as np
import pytest

from src.capacity import VOTES
from src.conduit_policy import (
    CURRENT,
    FREE,
    HYBRID,
    MAIN,
    PLANS,
    RANK,
    RETURN,
    TERMS,
    TRIALS,
    charges,
    ranker,
    returned,
    votes,
)


def test_pricing():
    assert CURRENT[0] == MAIN and TERMS[MAIN] == 16 and CURRENT[-1] == FREE
    assert (ranker(RETURN), returned(RETURN)) == ("equilibrium", "exchange")
    assert (ranker(RANK), returned(RANK)) == ("exchange", "equilibrium")
    for k in CURRENT:
        assert charges(k, 100, 11) == 100 + 11 * (k in HYBRID)
        assert charges(k, 100, 0) == 100
        assert charges(k, 100, 100) == 100 * (1 + (k in HYBRID))
        with pytest.raises(ValueError):
            charges(k, 100, 101)
    assert votes("span") == VOTES
    assert len(set(CURRENT)) == len(CURRENT) == 15
    assert {v[0] for v in TRIALS.values()} == set(PLANS)


def test_swapping_on_fixed_locations():
    from types import SimpleNamespace

    from src.conduit_policy import collect

    y = dict(question=np.array([1, 1]), lengths=np.full((2, 8), 17))
    actual = {p: {k: SimpleNamespace(tag=(p, k)) for k in votes(p)} for p in PLANS}
    result = collect(y, np.array([1, 6]), actual)
    assert result[MAIN] is result[RANK]
    assert result[RETURN].tag == ("earlier", "protected")
    np.testing.assert_array_equal(result[FREE].code, [2, 12])
