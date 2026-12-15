import numpy as np
import pytest

from src.shelves_grade import COMPARISONS, NAMES, SEEDS, estimates, paired, report, resamples


def example():
    rng = np.random.default_rng(433)
    scores = {
        k: rng.uniform(0.01, 2, size=(10, len(NAMES) + 1))
        for k in ("field", "reference", "trained", "maximum", "learned")
    }
    scores["trained"][:, :9] = np.nan
    return scores, [2, 3, 5]


@pytest.mark.parametrize("unit", SEEDS)
def test_independent_comparison(unit):
    scores, sizes = example()
    data = paired(scores, sizes, unit, draws=109)
    rng = np.random.default_rng(SEEDS[unit])
    if unit == "title":
        sample = rng.integers(3, size=(109, 3))
        base = {
            k: np.stack([v[:2].mean(0), v[2:5].mean(0), v[5:].mean(0)]) for k, v in scores.items()
        }
    else:
        sample = np.hstack(
            [i + rng.integers(n, size=(109, n)) for i, n in [(0, 2), (2, 3), (5, 5)]]
        )
        base = scores

    def trial(label, k):
        if not label:
            return 0
        z = base[label][sample].mean(axis=1)
        if k == "error":
            return np.sqrt(z[:, 0] / z[:, 1])
        return z[:, NAMES.index(k) + 1]

    assert len(data) == 10
    for (a, b, k), row in zip(COMPARISONS, data, strict=True):
        est = trial(a, k) - trial(b, k)
        np.testing.assert_allclose(np.quantile(est, [0.0025, 0.9975]), [row["lower"], row["upper"]])
        assert row["kind"] == ("difference" if b else "level")
    with pytest.raises(ValueError):
        paired(scores, [1, 7], unit)
    with pytest.raises(ValueError):
        paired(scores, sizes, unit, 0)


def test_pooled_and_equal():
    data, sizes = example()
    b = np.repeat([25, 26, 28], sizes)
    hops = np.arange(10) % 4 + 1
    aligned = np.ones(10, bool)
    strict = aligned & (b != 25)
    rows = report(data, b, hops, strict, aligned)
    for row in rows:
        k = row["reader"]
        if k == "trained":
            assert row["error"] == row["gap"] == ""
        if row["subset"] == "strict":
            assert row["book"] != 25
            assert row["titles"] == (2 if row["book"] in ("pooled", "equal") else 1)
        if row["book"] == "pooled" and row["subset"] == "all" and k == "field":
            assert row["error"] == pytest.approx(estimates(data[k].mean(axis=0))[0])
        if row["book"] == "equal" and row["subset"] == "all" and k == "field":
            expected = np.stack([data[k][b == i].mean(0) for i in [25, 26, 28]]).mean(0)
            assert row["error"] == pytest.approx(np.sqrt(expected[0] / expected[1]))
    with pytest.raises(ValueError):
        report(data, b[::-1], hops, strict, aligned)


def test_bad_calls():
    data, sizes = example()
    with pytest.raises(ValueError):
        paired(data, sizes, "none")
    with pytest.raises(ValueError):
        resamples(np.random.default_rng(7), "missing", sizes, 4)
    data["field"][0, 1] = 0
    with pytest.raises(ValueError):
        paired(data, sizes, "question")
    with pytest.raises(ValueError):
        estimates(np.zeros(4))
