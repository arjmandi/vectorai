import pytest

from src.snell_grade import commit, confirm, queue, verify_prices
from src.snell_policy import PRIMARY, labels
from tests.test_snell_policy import trial


def test_grade():
    view, raw, ledger, x, models, selected = trial()
    rules = labels(selected)
    assert queue(rules)[0] == PRIMARY and len(queue(rules)) == len(set(queue(rules)))
    actions, receipts = commit("test", view, raw, models, rules)
    assert set(actions) == set(rules) and len(receipts) == len(actions)
    area = []
    prices = []
    for a, h in confirm("test", view, raw, ledger, models, rules, actions):
        area.append(a)
        prices.extend(h)
    assert len(area) == 75
    assert verify_prices(area, prices) == 5625
    with pytest.raises(ValueError):
        verify_prices(area, prices[1:])
    prices[0]["reads"] = 0
    with pytest.raises(ValueError):
        verify_prices(area, prices)
