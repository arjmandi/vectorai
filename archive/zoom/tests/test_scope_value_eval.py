from itertools import permutations

import numpy as np

from src.scope_value import FUNCS
from src.scope_value_eval import SCORES, capacity, decisions, joint, sum_sources
from src.scope_value_probe import pair, targets


def test_all_outcomes_and_changed_polarity():
    y = np.array([[0, 1], [1, 0], [2, 1], [-1, 0], [2, 2]])
    group = np.array([0, 0, 1, 2, 3])
    owner = np.array([0, 0, 0, 1, 1])
    _, hot = targets(y)
    odd = pair(hot)
    yes = decisions(odd, hot, y, group)
    correct = decisions(-odd, hot[:, ::-1], y, group, True)
    unlike = decisions(odd, hot, y, group, True)
    assert np.array_equal(yes[0], correct[0])
    assert yes[0].sum(0)[:12].tolist() == [3, 6, 0, 0, 6, 0, 0, 4, 1, 9, 3, 4]
    assert unlike[0][:, 1].sum() == 0
    records = [correct if k == "exchange" else yes for k in FUNCS]
    full, swaps = joint(y, group, records)
    values, world = sum_sources(owner, group, full, swaps)
    assert values.shape == (2, 4, len(FUNCS), len(SCORES))
    assert world.sum((0, 1)).tolist() == [3, 0, 0, 4, 5, 5]
    assert not full[:, :, -3:].any()


def test_zero_band_and_partial_credit():
    y = np.array([[0, 1], [0, 2], [0, 1], [0, 0]])
    g = np.array([0, 1, 0, 3])
    odd = np.zeros((4, 3))
    odd[:, 0] = [1.1e-10, -1e-11, 0, 1e2]
    single = np.zeros((4, 2, 3))
    s = decisions(odd, single, y, g)[0]
    assert s[:, 1].tolist() == [2, 1, 1, 0]
    assert s[:, 2].tolist() == [0, 1, 1, 0]
    assert s[:, 3].tolist() == [0, 1, 0, 0]
    assert s[:, 4].tolist() == [1, 1, 1, 0]
    assert s[:, 7].tolist() == [0, 0, 0, 1]


def test_constant_limits_by_passage_include_only_those_questions():
    y = np.array([[0, 1], [1, 0], [0, 1], [1, 2], [2, 0], [1, 1], [1, 1], [-1, 0]])
    g = np.array([0, 0, 0, 1, 1, 3, 3, 2])
    bucket = np.array([0, 0, 0, 0, 0, 0, 0, 1])
    pop, cap = capacity(bucket, g, y)
    assert pop.tolist() == [[3, 2, 0, 2], [0, 0, 1, 0]]
    assert cap[0, 0, :4].tolist() == [7, 7, 2, 2]
    assert cap[0, 1, :4].tolist() == [5, 5, 0, 2]
    maximum = max(sum(2 * int(p[a] > p[b]) for a, b in y[:5]) for p in permutations(range(3)))
    assert cap[0, 1, 4] == maximum and cap[1, 1, 4] == 0


def test_public_report_matches_held_predictions_without_question_files():
    from experiments.scope_value_grade import evaluate
    from src.scope_pair import TIMES
    from src.scope_value import PRIMARY_TESTS
    from src.scope_value_eval import BOTH, CAP, TASKS, validate
    from src.scope_value_probe import random_signs
    from src.scope_value_report import report

    rng = np.random.default_rng(1284)
    who = np.repeat(np.arange(12), 5)
    y = np.tile([[0, 1], [1, 0], [2, 1], [-1, 0], [2, 2]], (12, 1))
    g = np.tile([0, 0, 1, 2, 3], 12)
    feature = rng.normal(size=(len(FUNCS), 2, len(who), 2, 8))
    _, hot = targets(y)
    feature[0, :, :, :, :3] = hot
    feature[1] = feature[0, :, :, ::-1]
    feature[FUNCS.index("query"), :, :, 1] = feature[FUNCS.index("query"), :, :, 0]
    signals = random_signs(12, 25)
    pop, cap = capacity(who, g, y)
    a, b, p, meta = evaluate([feature], 0, who, who % 3, y, g, signals)
    assert len(meta) == len(FUNCS)
    x = dict(
        strategies=np.array(FUNCS),
        measures=np.array(SCORES),
        panels=np.array(TASKS),
        world_fields=np.array(BOTH),
        cap_fields=np.array(CAP),
        refit_names=np.array(PRIMARY_TESTS),
        strengths=np.array(TIMES),
        population=pop,
        capacity=cap,
        score=np.stack([a, a]),
        paired=np.stack([b, b]),
        null=np.stack([p, p]),
    )
    validate(x)
    out = report(x)
    assert len(out["summary"]) == len(TIMES) * len(FUNCS) * len(TASKS)
    assert out["paired"][0]["earned"] == out["paired"][1]["earned"]
    assert out["paired"][0]["earned"] == out["permutation"][0]["earned"]
    assert out["paired"][0]["n"] == 48 and out["paired"][0]["control"] == 18
    assert out["paired"][0]["observed"] > 0
    assert out["permutation"][0]["adjusted_p"] <= 1
    assert out["world"][0]["follow_both"] == len(y)
