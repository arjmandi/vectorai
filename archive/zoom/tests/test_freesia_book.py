import numpy as np
import pytest

from src.freesia import Requests
from src.freesia_book import panel, schedule, validate, verify


def fake(prompts):
    n = len(prompts)
    lookup = np.arange(30 * n).reshape(30, n, 1).repeat(3, axis=-1)
    return Requests(
        tuple("v" + str(i) for i in range(n)),
        lookup,
        np.arange(30).repeat(n),
        tuple((a, 1) for a in prompts) * 30,
        np.zeros_like(lookup),
        np.ones_like(lookup),
    )


def test_verified_recurrence():
    a = fake([4, 8])
    hit, table, signatures = schedule(a)
    assert len(hit) == 60
    table[:, 0] = np.arange(60) + 2
    table[:, 1] = 1
    base = panel(a, table, signatures)
    verify(a, base)
    b = fake([3, 8, 4])
    pos, new, sig = schedule(b, base)
    assert len(pos) == 30 and list(pos) == list(range(0, 90, 3))
    assert new[2, 0] == 2 and new[4, 0] == 5
    with pytest.raises(ValueError):
        panel(b, new, sig)
    new[pos, :] = 9
    z = panel(b, new, sig)
    assert z["capped"].sum() == 30
    z["inlen"][1] += 1
    with pytest.raises(ValueError):
        verify(b, z)


def test_wrong_boundary_is_fatal():
    a = np.full((2, 48), -1)
    a[:, 0] = 6
    with pytest.raises(ValueError):
        validate(a)
    a[:, 1] = 1
    a[0, 2] = 6
    with pytest.raises(ValueError):
        validate(a)
    with pytest.raises(ValueError):
        schedule(fake([1, 1]))
