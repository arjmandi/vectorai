import numpy as np

from src.tamarind_grade import archive, choices, contrasts, groups, ranks, scoreboard, select
from src.tamarind_search import MENU, NAMES, K


def test_grade_counts_misses_including_rank_25():
    y = np.broadcast_to(np.arange(K), (len(MENU), 5, K))
    x = ranks(y, np.array([0, 5, 7, 23, 24]))
    assert np.array_equal(x[4], [1, 6, 8, 24, 25])
    summary = scoreboard(x, "full")
    assert summary[0]["hits"] == 3 and summary[0]["missed"] == 2
    assert summary[1]["at24"] == 80 and summary[2]["at8"] == 60
    assert np.isclose(summary[3]["mrr24"], 20 * (1 + 1 / 6 + 1 / 8 + 1 / 24))


def test_ties_and_reselection_on_articles():
    x = np.full((len(MENU), 48), 25)
    pools = choices()
    lead = min(pools["focus"], key=lambda i: NAMES[i])
    x[lead] = 8
    for j in pools["focus"]:
        x[j] = 8
    j, k = pools["direct6"][:2]
    x[j, :24] = 1
    x[k, 24:] = 1
    p = select(x)
    i, g = groups(p)
    assert i == lead and len(g["all_direct"]) == 276 and i not in g["other"]
    panel = contrasts(x, np.arange(48), "full", p, 500)
    (r,) = [z for z in panel if z["metric"] == "at8" and z["against"] == "all_direct"]
    assert r["delta"] == 50 and r["hi"] == 50 and r["lo"] < 43
    (r,) = [z for z in panel if z["metric"] == "at8" and z["against"] == "other"]
    assert r["delta"] == r["lo"] == r["hi"] == 0 and r["ties"] == 500
    x[lead, 0] = 4
    x[lead + 1, 0] = 2
    assert select(x)[0]["index"] == lead + 1


def test_article_totals_and_floor_integer_rounding():
    x = np.full((len(MENU), 2048), 25)
    x[:, :1869] = 8
    x[1, 1869:1889] = 2
    r = scoreboard(x, "queue")
    assert r[0]["strict_room"] == -20 and r[0]["slack_room"] == 0
    assert r[1]["strict_room"] == 0 and r[1]["slack_room"] == 20
    a = archive(x, np.arange(2048) % 48)
    assert a["scores"][3, 1].sum() == 1889 and a["weights"].sum() == 2048
