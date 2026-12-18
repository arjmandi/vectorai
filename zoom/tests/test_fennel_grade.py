from types import SimpleNamespace

import numpy as np

from src.caraway_labels import Mark, Truth, quality, visible_gold
from src.chervil_field import METHODS
from src.fennel import NAMES, POLICIES, pack
from src.fennel_labels import decisions, screen
from src.fennel_stats import choose, pairs, read
from src.fennel_stats import pack as stats


def test_multi_and_consistency():
    truth = Truth.from_marks(
        (
            Mark(0, (5, 18), ((5, 7), (14, 17))),
            Mark(1, (23, 27), ((24, 26),)),
            Mark(0, (5, 18), ((5, 7), (14, 17))),
            Mark(-1, None, None),
            Mark(-1, None, None),
        ),
        2,
    )
    ids = np.arange(30)
    book = visible_gold(truth, ids)
    views = [[(5, 7), (15, 17), (23, 25)], [(5, 7), (14, 17), (23, 25)], [(5, 18), (23, 27)]]
    z = pack([views])
    g = screen(z, book)
    assert g["text"].tolist() == [[0, 1, 1]]
    assert g["both"].tolist() == [[0, 0, 1]]
    assert g["context"][0, 1] == 5 / 13 and g["fraction"][0, 1] == 0.5
    for i, parts in enumerate(views):
        for k, r in quality(parts, book).items():
            assert g[k][0, i] == r


def test_visible_refusals_and_verdict():
    n = len(POLICIES)
    z = pack([[[(14, 15)], [(13, 16)], [(12, 17)]] for _ in range(n)])
    e = SimpleNamespace(
        cs=np.array([[12, 17, 1]]),
        src=np.array([[0, 12, 17, 12, 17]]),
        ids=np.arange(24),
        unit=(((13, 16),),),
    )
    for answer, tag, expected in [
        (((13, 16),), 0, [0, 1, 1]),
        (1, -3, [0, 0, 1]),
        (0, -2, [0, 0, 1]),
    ]:
        marks = Truth.from_marks((Mark(0, (12, 17), answer),) * 2, 2)
        d = decisions(z, e, np.tile([0, tag], (len(METHODS), 1)), marks)
        assert np.array_equal(d["given"], d["correct"])
        assert d["given"][0].tolist() == expected and (d["pair"] == [0, 0, 1]).all()
        d = decisions(z, e, np.tile([-1, tag], (len(METHODS), 1)), marks)
        assert not d["verdict"].any() and not d["pair"].any()


def test_max_per_draw_and_width():
    cols = ("text", "given", "correct")
    n = 6
    m = np.zeros((n, 3, len(POLICIES), 3), "i")
    h = next(i for i, p in enumerate(POLICIES) if p.candidate)
    x, y = [i for i, p in enumerate(POLICIES) if p.control][:2]
    m[:3, :, h] = 1
    m[:4, :, x, 0] = 1
    m[2:, :, y, 1:] = 1
    data = np.column_stack([np.ones((n, 4), "i"), m.reshape(n, -1)])
    d = stats(np.array(cols), {"val": m.sum(0)}, [(str(i // 2), False) for i in range(n)], data)
    assert choose(d) == h and len(read(d, "val")[0]) == 3
    table = pairs(d, "val", h, draws=500)
    focus = {r["width"]: r for r in table if r["metric"] == "text" and r["against"] == "direct"}
    assert focus["48"]["leader"] == NAMES[x] and focus["224"]["leader"] == NAMES[y]
    assert np.isclose(focus["mean"]["rival"], 400 / 6)
    assert np.isclose(focus["fixed"]["rival"], 800 / 18)
    assert focus["mean"]["delta"] < focus["fixed"]["delta"]
