import numpy as np
import pytest

from src.azalea_display import atoms, closed, expose, policy_names
from src.azalea_scope import Guard, contains


def example():
    s = np.array([[[[0, 2], [4, 7]], [[4, 7], [1, 3]]]])
    p = np.array([[[0.9, 0.1], [0.3, 0.7]]])
    z = np.array([[0.4, 0.75]])
    g = Guard.make("It was not easy. I saw why.".split())
    return g, dict(
        prior_location=z,
        prior_span=s,
        prior_mass=p,
        direct_near_mass=p,
        direct_location=z,
        direct_near_span=s,
    )


def test_close_and_combine():
    g, d = example()
    a, b = atoms(d, 0, "direct_near_65_50")
    s, w = closed(g, a, b)
    assert s.tolist() == [[0, 4], [4, 7]]
    assert w.sum() == b.sum()
    assert abs(w.sum() - 2**30) < len(b)
    with pytest.raises(ValueError):
        closed(g, a, b, "invalid")


def test_decode_and_scope():
    g, d = example()
    choices, c = expose(g, d, 0, "prior")
    assert c[5] == c[7] == c[8]
    for path, gain in choices.values():
        assert all(g.inspect(r)["broken"] == 0 for r in path)
        assert contains(path[-1], path[0])
        assert min(gain) > 0


def test_parameters():
    assert len(set(policy_names())) == 85
    assert len(policy_names("joint_near_65_0__coupled")) == 87
    with pytest.raises(ValueError):
        policy_names("prior__coupled")
