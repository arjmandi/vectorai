from types import SimpleNamespace

import numpy as np

from src.almond_panel import READERS
from src.caraway_scope import END
from src.chervil_field import METHODS, NULL, YES
from src.lupine_answer import TAGS
from src.lupine_grade import BASE, MAIN, fresh, grade, original


def test_history_counts_only_whole_sets_and_distinguishes_a_verdict():
    e = SimpleNamespace(
        ids=np.arange(20), bits=np.full(20, END), unit=(((3, 4),), ((3, 4), (7, 8)))
    )
    t = SimpleNamespace(short=(1, ((3, 4), (7, 8))), long=(), text=(((3, 4), (7, 8)),))
    raw = np.zeros((len(READERS), len(METHODS)), int)
    raw[0, 1:3] = 1
    raw.ravel()[BASE] = YES
    issued = raw.copy()
    issued[0, 2] = NULL
    y, z, v = original([e] * len(READERS), raw, issued, t)
    assert list(v) == [True, True]
    assert not y[0].any() and y[1:].sum() == 10
    assert np.array_equal(z[BASE], [1, 1, 1]) and not z[2].any()
    assert y[2].all() and not y[BASE].any()


def test_threshold_and_historical_verdict_priority():
    n, m = 3, len(TAGS)
    source = np.zeros((n, m, 6, 2), int)
    source[:, :, 0] = [0, 3]
    d = dict(
        scores=np.full((n, m, 2), -0.8),
        sizes=np.ones((n, m), int),
        costs=np.full((n, m), 104),
        source=source,
    )
    d["scores"][2, :, 1] = -1.3
    t = SimpleNamespace(text=(((0, 3),),), long=(), short=(((0, 3),),))
    raw = np.stack([fresh(d, i, t) for i in range(3)])
    verdict = np.array([[1, 0], [0, 0], [1, 1]], bool)
    z = grade(d, raw, -np.ones((m, 2)), verdict, np.zeros(n, bool))
    assert np.array_equal(z[:, MAIN, 1], [1, 1, 1])
    assert np.array_equal(z[:, MAIN + 1, 1], [0, 1, 1])
    assert np.array_equal(z[:, MAIN + 2, 0], [1, 1, 0])
    assert np.array_equal(z[:, MAIN + 3, 0], [1, 1, 1])
    assert np.array_equal(raw[0, 0], [1, 0, 0, 1, 1])
