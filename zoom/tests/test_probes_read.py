from fractions import Fraction as F

import pytest

from src.probes_read import evaluate, instruments, quantize, readout, validate_corners

PRICE = list(range(1, 17))


def test_ties_to_even_signed_unsigned():
    assert quantize(F(1, 14), 4) == 0
    assert quantize(F(3, 14), 4) == F(2, 7)
    assert quantize(-F(5, 14), 4) == -F(2, 7)
    assert quantize(F(1, 30), 4, False) == 0
    assert quantize(F(3, 30), 4, False) == F(2, 15)
    for x in (-1, 0, 1):
        assert quantize(F(x), 6) == x
    with pytest.raises(ValueError):
        quantize(-F(1, 5), 3, False)


def test_same_invisible_contrast_at_every_diagonal_resolution():
    validate_corners()
    base = []
    for s in range(16):
        a, b, c, d = (s >> j & 1 for j in range(4))
        base.append(F(1, 2) + F(1, 4) * (a - b) * (c - d))
    rows = evaluate(base, PRICE)
    diag = {r["design"]: r for r in rows if r["width"] == 0 and r["design"].startswith("d")}
    assert diag["d4"]["lost"] == diag["d65537"]["lost"] == 2
    assert diag["d4"]["mae"] == diag["d65537"]["mae"] > 0
    assert diag["d65537"]["components"] == 4 * 65537
    for r in rows:
        if not r["lost"] and not r["width"]:
            assert r["exact"] and not r["changed"]


def test_direct_and_sampled_ties_and_adverse_decisions():
    true = [F(0)] * 16
    true[1] = F(99, 100)
    true[2] = F(1)
    result = readout(true, [F(int(x > 0)) for x in true], PRICE)
    assert result["changed"] == result["harmful"] == 1
    assert not result["avoidable"]
    assert result["largest_regret"] == 0.01
    rows = evaluate(true, PRICE)
    assert any(r["width"] and r["harmful"] for r in rows)
    assert all(r["bits"] == r["components"] * r["width"] for r in rows)


def test_all_equal_answers_are_consistent_at_every_component_precision():
    rows = evaluate([F(1)] * 16, PRICE)
    assert all(r["exact"] and not r["changed"] for r in rows)
    with pytest.raises(ValueError):
        instruments()["d1"].algorithm("minimax")
    with pytest.raises(ValueError):
        evaluate([1] * 16, PRICE)
