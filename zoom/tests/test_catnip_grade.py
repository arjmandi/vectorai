import numpy as np

from src.catnip_display import NAMES, exact
from src.catnip_features import DIMS, Store, design
from src.catnip_grade import chosen, collect, verify
from src.catnip_stats import intervals
from src.lilac import Input
from src.thistle_panel import evaluate


def test_repeated_words_and_visibility():
    raw = []
    rows = []
    for pid in (1, 2):
        for j, cue in enumerate(("not ", "possibly ", "not really ", "")):
            item = Input(
                "The weather "
                + "may " * 26
                + "matter. "
                + "It may "
                + cue
                + "rain. "
                + "Rain " * 26
                + "falls.",
                "Can the rain fall?",
            )
            raw.append(
                dict(
                    PassageID=pid,
                    QuestionID=1,
                    PassageEditID=j,
                    sentence2=item.question,
                    label="no" if "not" in cue else "yes",
                )
            )
            rows.append(item)
    s = Store.from_rows(rows)
    x = design(s.x, np.full((len(s.x), 3), 0.2))
    beta = np.random.default_rng(42).standard_normal((12, DIMS))
    views = np.stack(
        [
            exact(item, p, x[s.location(i)], beta)[0]
            for i, (item, p) in enumerate(zip(rows, s.pages, strict=True))
        ]
    )
    c = collect(raw, rows, views)
    _, _, d = evaluate(raw, rows, "dev")
    verify(c, d["counts"])
    sample = chosen(c)
    results = intervals(c, sample, draws=25)
    assert all(r["gap"] == 0 for r in results if r["width"] == 224)
    assert any(r["pool"] == "direct" and r["entries"] == 121 for r in results)
    assert c.shape[1] == len(NAMES)


def test_pools_reselect_by_draw():
    from src.catnip_grade import LABELS

    counts = np.ones((2, len(NAMES), 4, len(LABELS)), "i")
    counts[:, :, 1:3, 1] = 0
    counts[0, 0, 1, 1] = 1
    counts[1, -1, 1, 1] = 1
    res = intervals(counts, chosen(counts), draws=512)
    (r,) = [
        z for z in res if z["pool"] == "direct" and z["outcome"] == "required" and z["width"] == 48
    ]
    assert r["gap"] == -50 and r["lower"] == -100 and r["upper"] == -50
