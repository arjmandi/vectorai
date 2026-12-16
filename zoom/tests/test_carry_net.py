import pytest

from experiments.carry_net import expected, sensitivity


@pytest.mark.parametrize("p", [0, 0.25, 0.5, 0.9, 1])
def test_sensitivity(p):
    for again in (True, False):
        r = sensitivity([12, 36, 45, 158], [100, 200, 400], [110, 210, 430], p, again)
        assert r["spent"] == pytest.approx(12 + 24 * p + 9 * p**2)
        assert r["reference_words"] == pytest.approx(
            100 + p * 200 + p**2 * 400 if again else 100 + p * 100 + p**2 * 200
        )
        for k, m in (("break_even", 1), ("twice_until", 2)):
            x = r[k]
            assert x >= 0
            assert (r["full"] + x * r["reference_words"]) == pytest.approx(
                m * (r["spent"] + x * r["shown"])
            )


def test_equal_context_and_no_doubling():
    r = sensitivity([12, 36, 45, 48], [100, 200, 400], [100, 200, 400], 1.0, True)
    assert r["break_even"] == ""
    assert r["twice_until"] == ""
    with pytest.raises(ValueError):
        expected([2, 4, 8], 1.1)
