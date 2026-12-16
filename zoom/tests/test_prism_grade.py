import pytest

from src.prism_grade import check_bills, commit, experiments, queue
from src.trail_policy import laws
from tests.test_lantern_stage import example


@pytest.mark.parametrize("seed", [4, 17, 81])
def test_forecast(seed):
    y, raw, tables, est, ledger = example(seed, 25)

    class Predict:
        def predict(self, visible, name):
            assert visible is y
            return tables[name, False]

    params = laws(est, Predict(), y)
    decisions, reports = commit("demo", est, y, raw, params)
    assert len(queue()) == len(set(queue())) and len(experiments()) == len(decisions) == 26
    assert [len(x) for x in reports] == [2, 24, 18, 6]
    for v in reports[1]:
        assert v["n"] == 25 and v["lower"] <= v["upper"] + 1e-10
        assert (v["seconds"] is None) == v["method"].endswith("adaptive")
    for _, _, counts in check_bills(ledger, decisions):
        assert counts.sum() == 25
    mask, bill = next(iter(decisions.values()))
    with pytest.raises(ValueError):
        list(check_bills(ledger, {"bad": (mask, bill + 1)}))
