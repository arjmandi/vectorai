from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.turns import COSTS, SINGLE, formatted, passage, prompt, sequence, unfold


def test_releases():
    rows = unfold(np.array([[4, 1, 6]]), np.array([[[0, 0, 1], [0, 1, 1], [1, 1, 1]]], bool))
    assert sequence([6, 1, 4], rows[0]) == [(6,), (6, 1), (6, 1, 4)]
    with pytest.raises(ValueError):
        sequence([1, 4, 6], rows[0])
    with pytest.raises(ValueError):
        sequence([6, 1, 4, 7], rows[0])
    with pytest.raises(ValueError):
        unfold(np.array([[1, 2]]), np.array([[[0, 1], [1, 0]]], bool))
    with pytest.raises(ValueError):
        unfold(np.array([[1, 1]]), np.array([[[1, 1]]], bool))


def test_prompts():
    d = passage(31, " hello ")
    assert d == "[32] hello\n\n"
    assert d in prompt("Is she here?", [d])
    assert formatted(prompt("Is she here?", [], True)).endswith("assistant\n")
    with pytest.raises(ValueError):
        prompt("ok?", [d], True)
    with pytest.raises(ValueError):
        formatted("<|im_start|>")


def readings(extra=True):
    rows = []
    for j, k in product(range(19), range(1, 5)):
        for role in (*SINGLE, "memory", "gold", "progress", *(("source", "cold") if extra else ())):
            series = role in ("progress", "cold", "source")
            for level in range(4 if series else 1):
                units = (1, 2, 4, 6)[level]
                use = units - (0, 1, 2, 4)[level] if role == "progress" else units
                f1 = float(level == k - 1)
                rows.append(
                    dict(
                        item=j * 4 + k,
                        hop=k,
                        book=j,
                        wave=1 if extra else 2,
                        role=role,
                        level=level,
                        answer=str(f1),
                        fingerprint=str(level),
                        f1=f1,
                        em=f1,
                        joint=f1,
                        complete=int(level >= k - 1),
                        fraction=min(1.0, (level + 1) / k),
                        abstain=int(level < k - 1),
                        words=COSTS[level],
                        length=3,
                        read=0.1,
                        initial=0.2,
                        generated=1,
                        prefill=use * 100,
                        seconds=use + 0.05,
                        first=use,
                        prepare=0.001,
                    )
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("extra", [True, False])
def test_comparison(extra):
    pytest.importorskip("tokenizers")
    from experiments.turn_score import brief, compare, decisions, shifts, unknown

    assert unknown("Unknown.") and unknown("  The answer is unknown")
    assert not unknown("No")
    data = readings(extra)
    choices = decisions(data)
    a = choices[choices.method == "stop"]
    assert a.f1.mean() == 1 and a.turns.mean() == 2.5
    assert a.prefill.mean() == 325
    assert len(shifts(data)) == (13 if extra else 5)
    stat = next(s for s in brief(choices) if s["method"] == "progress" and s["group"] == "all")
    assert np.isclose(stat["seconds"], 6.2) and stat["n"] == 76
    results, hull = compare(choices)
    winner = next(
        s
        for s in results
        if s["metric"] == "f1" and s["method"] == "stop" and s["base"] == "step256"
    )
    assert winner["lo"] == winner["hi"] == 0.75
    if extra:
        assert len(hull) == 24
        assert all(np.isclose(v["value"], 0.75) for v in hull)
    else:
        assert not hull
