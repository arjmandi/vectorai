from dataclasses import replace

import numpy as np
import pytest

from src.beacon_field import SIZE
from src.snell_data import KEYS, NAMES
from src.snell_model import Step
from src.snell_policy import (
    ALL,
    PRIMARY,
    TAGS,
    choose,
    execute,
    fallback,
    grid,
    labels,
    offline,
    select,
    verify,
)
from tests.test_snell_model import sample


def synth(x, key, seed=10):
    rng = np.random.default_rng(seed)
    fitted = []
    for a in x:
        table = np.zeros((1, 31, 2))
        table[:, :, 0] = -1
        col = int(rng.integers(0, a.shape[1]))
        top = np.median(a[:, col])
        table[0, :3] = [
            [col, top],
            [-1, float(rng.choice([0.001, 0.125, 0.25]))],
            [-1, float(rng.choice([0.5, 0.75]))],
        ]
        fitted.append(Step(a.shape[1], 0, 1, table))
    return fitted


def trial():
    view, raw, _, ledger = sample()
    x = view.replay(raw)
    models = {k: synth(x, k, i) for i, k in enumerate(KEYS)}
    selected = []
    for name in NAMES:
        z = offline(x, models, (name, 0))
        choices = list(grid(view, ledger, name, 0, z, (0.0, 0.125, 0.25, 0.5)))
        choices.extend(fallback(view, ledger, name))
        selected.extend(choose(choices, name))
    return view, raw, ledger, x, models, selected


def test_decisions():
    view, raw, ledger, x, models, selected = trial()
    rules = labels(selected)
    assert len(ALL) == 22 and len(TAGS) == 7 and PRIMARY in rules and len(rules) == 154
    verify(view, raw, ledger, models, selected)
    for g in rules.values():
        z = offline(x, models, g.model())
        paid = select(view, z, g)
        act, n = execute(view, raw, models, g)
        assert np.array_equal(act.mask, paid)
        hidden = raw.copy()
        hidden[(paid[:, None] & (1 << np.arange(8))) == 0] = np.nan
        b, c = execute(view, hidden, models, g)
        assert n == c and np.array_equal(act.trace, b.trace)
        assert np.array_equal(act.billed, ledger.choose(paid)["tokens"])
        if g.fixed == -1:
            assert n == np.sum(np.minimum(8, SIZE[paid] + 1)) - (g.start < 0) * len(paid)
    with pytest.raises(ValueError):
        labels(selected[:-1])
    with pytest.raises(ValueError):
        replace(rules[PRIMARY], fixed=-1, start=-1).check()
    with pytest.raises(ValueError):
        replace(rules[PRIMARY], fixed=1).check()


def test_mask_reached():
    view, raw, ledger, x, models, selected = trial()
    name = "option_protect"
    z = offline(x, models, (name, 0))
    for record in grid(view, ledger, name, 0, z, (0.0, 0.125, 0.25, 0.5)):
        from src.snell_policy import Policy

        rule = Policy(**{k: record[k] for k in Policy.__dataclass_fields__})
        mask = select(view, z, rule)
        act, _ = execute(view, raw, models, rule)
        assert np.array_equal(mask, act.mask)
        assert np.isclose(SIZE[mask].mean(), record["reads"])
        assert np.isclose(ledger.choose(mask)["f1"].mean(), record["f1"])
