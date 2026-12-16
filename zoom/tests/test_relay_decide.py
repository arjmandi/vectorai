import numpy as np
import pytest

from experiments.relay_decide import MODES, Case, all_names, compare, equal, run_pass
from src.enumeration import Request
from src.membership import vocabulary
from src.tally_choice import Decision


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("n", [2, 4, 8, 16, 24, 64])
def test_identities(single, n):
    results = all_names(n, single, np.random.default_rng(728))
    assert len(results) == 6
    assert {q["changes"] for q in results} == {0}
    assert len({q["checked"] for q in results}) == 1
    assert [q["rank"] for q in results] == [1, 2] * 3


def test_replay():
    rng = np.random.default_rng(325)
    samples = []
    for n in range(1, 75):
        words = tuple(rng.choice(["Bb", "BB", "a", "C", "D", "C Bb", "D c", "?", "D"], n))
        samples.append(
            Case(
                Request(("Who",), words),
                rng.normal(size=(n, 2)),
                vocabulary(words),
                rng.normal(size=4),
            )
        )
    d = Decision(12, 4, 0.5, 0.75, 0.75, 0.0, 0.5, 0.5)
    gold, _ = run_pass(samples, d, "old")
    for mode in MODES:
        tested, _ = run_pass(samples, d, mode)
        row = compare(gold, tested, mode)
        assert row["changes"] == 0 and row["shown"] > 0
        assert row["views"] == 3 * len(samples)
        assert 4 * row["names"] == row["checked"]
    repeated, _ = run_pass(samples, d, "old")
    for (a, _), (b, _) in zip(gold, repeated, strict=True):
        if len(a.spans):
            assert equal(a, b) == 0
            a.spans[-1, 0] += 1
            with pytest.raises(ArithmeticError):
                equal(a, b)
            return
    raise AssertionError("Expected a candidate")
