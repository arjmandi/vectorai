import numpy as np
import pytest

from src.horizon_policies import COUNT, ordered, pooled, score
from src.velocity_apply import budgets
from src.velocity_fit import Path, fit_gates, risks
from src.velocity_window import calibrate


def test_disjoint_replay():
    rng = np.random.default_rng(10820)
    devs = []
    answers = []
    for i in range(124):
        n = 2 + i % 4 if i < 118 else 17
        hidden = rng.normal(size=(n, 36, 13)).astype(np.float16)
        raw = np.cumsum(rng.normal(size=(n, 36, 4)), axis=1).astype(np.float32)
        devs.append(
            Path(
                i if i < 118 else i - 118,
                305,
                rng.integers(30, 90, n),
                hidden,
                raw,
                raw[:, -1].copy(),
            )
        )
        answers.append((rng.integers(4, size=n), rng.random(n) < 0.4))
    gates, _ = fit_gates(devs[:48], devs[48:59])
    calibration = devs[59:118]
    events = risks(calibration, gates)
    data, _ = calibrate(calibration, gates, events)
    extra = ordered(data)
    initial = budgets(events)
    results = []
    for q, (gold, hard) in zip(devs[118:], answers[118:], strict=True):
        group = score(q, gold, hard, gates, initial, extra)
        assert len(group) == COUNT
        for row in group:
            assert row["changed"] + row["same"] == row["n"]
            assert row["debit"] <= row["risk"] + 1e-14
            assert row["kl"] >= 0
        results.extend(group)
    summary, bands = pooled(results, 6)
    assert len(summary) == COUNT
    assert {k for k in bands} == {"same", "correct", "hard_correct"}
    for r in summary:
        if r["kind"] == "stop":
            assert r["agreement_gain"] <= 1e-14
            assert r["accuracy_gain"] <= 1e-14
        if r["method"] in ("tile", "full"):
            assert r["same"] == r["n"] and r["kl"] == 0 and r["mean_depth"] == 36
    with pytest.raises(ArithmeticError):
        pooled(results[:-1], 6)
    with pytest.raises(ValueError):
        score(q, gold[:-1], hard, gates, initial, extra)
