import pytest

from src.reserve_grade import PRIMARY, confirm, inspect, queue
from src.reserve_policy import register
from src.snell_grade import commit, verify_prices
from tests.test_reserve_policy import trial


def test_grade():
    view, raw, ledger, x, models, selected = trial()
    rules = register(selected)
    assert queue(rules)[0] == PRIMARY and len(queue(rules)) == len(set(queue(rules)))
    actions, receipts = commit("test", view, raw, models, rules)
    assert set(actions) == set(rules) and len(receipts) == len(actions)
    area = []
    prices = []
    info = []
    for a, h in confirm("test", view, raw, ledger, models, rules, actions, info):
        area.append(a)
        prices.extend(h)
    assert len(area) == 80
    assert verify_prices(area, prices) == 6000
    assert inspect(info) == 5 * 13 * 8
    with pytest.raises(ValueError):
        inspect(info + info[:1])
    info[0]["bias"] = 1e9
    with pytest.raises(ValueError):
        inspect(info)
