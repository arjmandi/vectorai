import numpy as np
import pytest

from src.chord import field
from src.crown_bounds import lookup
from src.crown_certify import certify


@pytest.mark.parametrize("seed", range(60))
def test_proof(seed):
    n = 3 + seed % 9
    rng = np.random.default_rng(seed)
    a, b = rng.integers(-4, 5, (2, n)).tolist()
    if seed % 3 == 0:
        b = [s + 2 for s in a[::-1]]
    ans = certify(a, b, (1, 1), 30)
    ref = lookup(a, b, 10**70)
    values = {(i, j): ref(i, j) for i in range(n) for j in range(i, n)}
    top = max(v[0] for v in values.values())
    trips = sorted((j - i, i, j) for (i, j), q in values.items() if q[1] >= top)
    if ans["proven"]:
        assert (ans["i"], ans["stop"] - 1) == trips[0][1:]
        assert len(trips) == 1 + ans["mirror_tie"]
    elif len(trips) == 1:
        assert certify(a, b, (1, 1), 70)["proven"]


def test_correction():
    for n in (64, 256):
        a, b = field("peaks", n).astype(int).T.tolist()
        result = certify(a, b, (n - 1, n - 1), 72)
        assert result["proven"] and result["corrected"]
        assert result["mirror_tie"] == int(n == 256)
        assert (result["i"], result["stop"]) == (0, 1)


def test_refuse_uncertainty():
    a, b = field("peaks", 64).astype(int).T.tolist()
    assert not certify(a, b, (63, 63), 8)["proven"]
    with pytest.raises(ValueError):
        certify(a, b, (0, 64), 30)
    with pytest.raises(ValueError):
        certify(a, b, (0, 2), 0)
    with pytest.raises(ArithmeticError):
        certify([-64] * 4, [-64] * 4, (1, 2), 8)
