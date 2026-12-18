import numpy as np
import pytest

from src.clover import Policy
from src.clover_choice import choose, trials
from src.clover_compare import paired, panel, weights
from src.clover_features import designs
from src.clover_grade import METRICS, TALLY, aggregate, summaries
from src.lilac import ANSWERS
from src.lilac_grade import evaluate, sample


def inputs():
    return [
        dict(
            PassageID=j // 2,
            QuestionID=j,
            PassageEditID=k,
            sentence2=str(j),
            label="maybe" if j == 0 and k == 2 else ANSWERS[(j + k) % 3],
        )
        for j in range(12)
        for k in range(4)
        if j % 2 == 0 or k != j % 4
    ]


def test_counts_match_independent_dictionary_grader():
    rows = inputs()
    votes = np.random.default_rng(59132).integers(0, 3, size=(len(rows), 4, 5), dtype="i1")
    out = aggregate(rows, votes)
    pol = [Policy("daisy", str(i), "letter", "history", "raw", 1) for i in range(5)]
    report = summaries(pol, out, "dev")
    for a in range(4):
        estimates = {p.name: [ANSWERS[v] for v in votes[:, a, j]] for j, p in enumerate(pol)}
        old = evaluate(rows, "dev", estimates)
        totals, draws = sample(old, "dev", draws=200)
        for i, _k in enumerate(METRICS):
            vals = panel(out["values"][:, :, :, i], out["count"][:, i], weights(6, 200))
            np.testing.assert_allclose(vals[:, a], draws[:, :, i], atol=1e-10)
        for j, t in enumerate(totals):
            r = report[j * 4 + a]
            assert all(t[k] == r[k] for k in (*METRICS, *TALLY[:3], *TALLY[7:], "uncovered"))


def policies(model):
    if model == "daisy":
        pre = [
            Policy("daisy", k, "letter", "final", "raw", 1 + int(k == "flow1"))
            for k in ("letter", "flow1", "alternate")
        ]
    else:
        pre = [
            Policy(model, "full_" + k, y, "full", "raw", b)
            for k, y, b in [("base", "neutral", 1), ("flow1", "assign", 4), ("vote", "orders", 4)]
        ]
    return pre + [p for d in designs(model) for p in d.policies()]


@pytest.mark.parametrize("model", ["bluebell", "daisy"])
def test_winner_is_reselected_for_every_resolution(model):
    rows = inputs()
    pol = policies(model)
    votes = np.random.default_rng(4265).integers(0, 3, size=(len(rows), 4, len(pol)), dtype="i1")
    out = aggregate(rows, votes)
    choice = choose(pol, out)
    checks = trials(pol, choice)
    comparisons = paired(pol, out, choice, draws=200)
    assert len(comparisons) == len(checks) * len(METRICS) * 5
    for j in range(0, len(comparisons), 5):
        row = comparisons[j : j + 5]
        assert row[4]["delta"] == pytest.approx(sum(t["delta"] for t in row[1:4]) / 3)
        assert row[4]["sim_lo"] <= row[4]["lo"] <= row[4]["hi"] <= row[4]["sim_hi"]
    # Reordering the observations leaves every total unchanged.
    z = aggregate(rows[::-1], votes[::-1])
    assert np.array_equal(out["values"].sum(0), z["values"].sum(0))
    assert np.array_equal(out["moves"], z["moves"])


def test_loses_after_being_correct_even_if_it_returns():
    rows = inputs()
    votes = np.zeros((len(rows), 4, 1), "i1")
    j = next(i for i, v in enumerate(rows) if v["label"] == ANSWERS[0])
    votes[j, 2, 0] = 1
    d = aggregate(rows, votes)
    assert d["moves"][2, 0, 4] == 1 and d["moves"][3, 0, 5] == 1
    assert d["moves"][3, 0, 6] == 1
    assert d["all_three"][:, 0, 0].sum() == d["values"][:, 1, 0, 0].sum() - 1
