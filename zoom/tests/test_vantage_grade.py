import numpy as np
import pytest

from experiments.vantage_grade import cost, head
from src.council import proposals
from src.vantage_vote import AT, EARLY, LIMIT
from src.velocity_apply import FOUR, QWEN, VOCAB
from src.velocity_fit import DEPTHS


@pytest.mark.parametrize("name", EARLY)
def test_undercount(name):
    from test_vantage import voter

    m = voter()
    z = np.ones((1, len(DEPTHS), len(m.gates), 4))
    bank = {w.name: w for w in proposals(z, m.params, m.gates)}
    start = m.rule(name)["start"]
    bill = bank[name].work(start)
    for j in range(start, len(DEPTHS)):
        assert head(name, DEPTHS[j], m) == bill[j]
    assert head(name, 36, m) == bill[-1] + VOCAB
    assert head("change28", LIMIT, m) == bank["change"].fixed[AT]
    assert head("vote28", LIMIT, m) == bank["local_human"].fixed[AT]


@pytest.mark.parametrize("p", [4, 521])
def test_separated_and_packed(p):
    from test_vantage import voter

    m = voter()
    lens = [3, 8]
    calls = [dict(start=0, end=2, tokens=11, stage=[36, 36])]
    charge, extra = cost(lens, [36, 36], p, calls, "tile", m)
    assert charge == 2 * FOUR + 36 * (11 * QWEN.dense + QWEN.pair * (p * 11 + 6 + 36))
    assert charge + extra == 2 * FOUR + 36 * (11 * QWEN.dense + QWEN.pair * (p + 11) * 11)
    pairs = [dict(start=0, end=1, tokens=3, stage=[36]), dict(start=1, end=2, tokens=8, stage=[36])]
    separate, smaller = cost(lens, [36, 36], p, pairs, "tile", m)
    assert charge == separate and smaller < extra
    with pytest.raises(ValueError):
        cost(lens, [36, 36], p, [dict(calls[0], tokens=10)], "tile", m)
