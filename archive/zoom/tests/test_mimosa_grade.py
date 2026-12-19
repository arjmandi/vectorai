import numpy as np
import pytest

from src.mimosa_grade import CERTS, LABELS, flags, inspect, selection
from src.mimosa_views import MASS, PLANS, POLICIES, PRIME


def blank():
    n, k = len(POLICIES), len(PLANS)
    account = np.zeros((16, k, len(MASS)))
    account[:, :, 0] = 30
    return dict(
        books=np.arange(16),
        totals=np.zeros((16, n, 3, len(LABELS)), int),
        losses=np.zeros((16, n, 2), int),
        probability=np.zeros((16, n, 3)),
        certificates=np.zeros((16, k, len(CERTS)), int),
        account=account,
        columns=np.asarray(MASS),
        checks=np.asarray(CERTS),
        labels=np.asarray(LABELS),
        plans=np.asarray(PLANS),
        names=np.asarray(POLICIES),
    )


def test_best_margin_before_total_then_name():
    f = flags()
    scores = np.zeros((len(POLICIES), 3), int)
    scores[:3] = [[20, 350, 399], [0, 400, 400], [100, 320, 350]]
    a, b, c = np.flatnonzero(f["main"] & f["coupled"])[:3]
    scores[a] = [0, 400, 400]
    scores[b] = [10, 310, 310]
    scores[c] = [10, 399, 399]
    choice = selection(scores)
    assert choice["direct"] == POLICIES[2] and choice["policy"] == PRIME
    assert choice["alternative"] == POLICIES[c]
    scores[0, 0] += 1
    assert selection(scores)["direct"] == POLICIES[0]
    scores[b] = scores[c]
    assert selection(scores)["alternative"] == min(POLICIES[b], POLICIES[c])


@pytest.mark.parametrize("kind", ["cut", "partial", "broken", "dropping", "negative", "rounding"])
def test_summary_guardrails(kind):
    data = blank()
    inspect(data, "val")
    f = flags()
    if kind in LABELS:
        data["totals"][0, f["full"], 0, LABELS.index(kind)] = 1
    elif kind == "dropping":
        data["totals"][0, f["ordered"], 1, 0] = 1
    elif kind == "negative":
        data["totals"][0, 0, 0, 0] = -1
    else:
        data["probability"][0, 0, 1] = 0.1
    with pytest.raises(ValueError):
        inspect(data, "val")


def test_ceiling_compares_each_question_to_itself():
    from src.mimosa_grade import ADDITIONAL, CHECKS, TERMS, book

    f = flags()
    m = len(POLICIES)
    j = int(np.flatnonzero(f["full"])[-1])
    panel = np.zeros((30, m, 3, len(TERMS)), np.int8)
    panel[17, j, 2, 0] = 1
    lost = np.zeros((30, m, 2), np.int8)
    ceiling = np.zeros((30, 3, 3), np.int8)
    extra = np.zeros((m, 3, len(ADDITIONAL)), int)
    views = dict(
        gain=np.zeros((30, m, 3)),
        proof=np.zeros((30, len(PLANS), len(CHECKS))),
        actual=np.zeros((30, m, 3)),
        mass=np.zeros((30, len(PLANS), len(MASS))),
    )
    ceiling[17, 2, 2] = 1
    stats = book(views, panel, lost, ceiling, extra)
    assert stats["totals"][j, 2, 0] == 1
    with pytest.raises(ValueError):
        book(views, panel, lost, np.roll(ceiling, 1, axis=0), extra)
