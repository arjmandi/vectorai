from dataclasses import replace

import numpy as np
import pytest

from src.reserve import KEYS, NAMES
from src.reserve_policy import PRIMARY, Setting, register, search, verify
from src.snell_policy import execute, offline, select
from tests.test_snell_model import sample
from tests.test_snell_policy import synth


def trial():
    view, raw, _, ledger = sample()
    x = view.replay(raw)
    models = {key: synth(x, key, i) for i, key in enumerate(KEYS)}
    selected = []
    for name in NAMES:
        table = [offline(x, models, (name, 0))]
        rows, picks = search(view, ledger, name, table, (0.0, 0.125, 0.25, 0.5))
        selected.extend(picks)
        assert all(t["family"].startswith(name + "_") for t in rows)
    return view, raw, ledger, x, models, selected


def test_service():
    view, raw, ledger, x, models, selected = trial()
    rules = register(selected)
    assert PRIMARY in rules and len(rules) == 147
    verify(view, raw, ledger, models, selected)
    for g in rules.values():
        z = offline(x, models, g.model())
        paid = select(view, z, g)
        hidden = raw.copy()
        hidden[(paid[:, None] & (1 << np.arange(8))) == 0] = np.nan
        act, _ = execute(view, hidden, models, g)
        assert np.array_equal(act.mask, paid)
    with pytest.raises(ValueError):
        register(selected[:-1])
    with pytest.raises(ValueError):
        replace(rules[PRIMARY], fixed=-1, start=-1).check()
    with pytest.raises(ValueError):
        Setting("whole_protect_paid").check()
    with pytest.raises(ValueError):
        search(view, ledger, "current", [np.zeros_like(z)], (0.25,))
