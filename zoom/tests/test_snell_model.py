from dataclasses import replace

import numpy as np
import pytest

from src.snell_data import KEYS, PREMIUM, Grades, Inputs, order_masks
from src.snell_model import Step, fit, folds, recover
from tests.test_lantern_stage import example


def sample():
    y, raw, _, _, ledger = example(562, 241)
    inputs = Inputs(y)
    d = Grades.from_ledger(inputs, ledger)
    return inputs, raw, d, ledger


def test_grades_and_histories():
    data, raw, d, ledger = sample()
    x = data.replay(raw)
    assert len(x) == 8 and all(data.n == len(v) for v in x)
    rows = np.arange(0, len(raw), 2)
    for k in range(8):
        paid = raw[rows[:, None], data.rank[rows, :k]]
        assert np.array_equal(data.at(rows, paid), x[k][rows])
    assert np.all(d.scores("protect", 4)[:, -1] == 0)
    assert np.all(d.scores("human", 4) >= 0) and np.all(d.eq[:, -1] == 1)
    assert np.all(d.f[:, 0] == ledger.f1[:, 0]) and np.all(d.f[:, -1] == ledger.f1[:, -1])
    assert np.all(d.s[:, 0] == ledger.source[:, 0]) and np.all(d.s[:, -1] == ledger.source[:, -1])
    for name, i in KEYS:
        t = d.labels(name, i)
        assert np.isfinite(t).all() and t.shape == (data.n, 8)
        if name.startswith("option_"):
            key = name.split("_")[1]
            score = d.scores(key, i)
            assert np.allclose(t.sum(1), score[:, -1] - score[:, 0])
        if name == "current":
            a, b = PREMIUM[i]
            assert np.allclose(t + d.scores("human", i)[:, :8], 1 + a * d.late + b * d.hard)
    with pytest.raises(ValueError):
        order_masks(data.rank * 0)
    hidden = raw.copy()
    hidden[:, 0, 6] = 0
    with pytest.raises(ValueError):
        data.replay(hidden)


def test_packed():
    table = np.zeros((1, 31, 2))
    table[:, :, 0] = -1
    table[0, :3] = [[0, 0.5], [-1, -3], [-1, 1]]
    model = Step(1, 1, 1, table)
    assert np.array_equal(model(np.array([[0.4], [0.5], [0.6]])), [0, 0, 1])
    bad = table.copy()
    bad[0, 0] = [1, 0.5]
    with pytest.raises(ValueError):
        replace(model, table=bad)(np.ones((3, 1)))
    with pytest.raises(ValueError):
        model(np.full((4, 1), np.nan))


def test_groups():
    with pytest.raises(ValueError):
        folds(np.arange(3))
    x = folds(np.arange(312) % 48)
    assert len(set(x)) == 4 and np.array_equal(x[:48], x[48:96])


@pytest.mark.parametrize("name", ["option_protect", "inside", "immediate_human"])
def test_roundtrip(name, tmp_path):
    try:
        import lightgbm

        assert lightgbm.__version__
    except (ImportError, OSError) as exc:
        pytest.skip(str(exc))
    data, raw, d, ledger = sample()
    x = data.replay(raw)
    row = fit(name, 1, x, d, np.arange(len(raw)) % 8, tmp_path, 3)
    assert row["checks"] >= 16 * len(raw)
    rule = recover(name, 1, row["sha256"], tmp_path)
    assert np.isclose(rule[0](x[0]).mean(), row["first"], rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        recover(name, 1, "", tmp_path)
