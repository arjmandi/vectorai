from types import SimpleNamespace

import numpy as np

from src.caraway_scope import END
from src.lupine import Layout
from src.lupine_answer import ARMS, COLUMNS, INDEX, TAGS, decode, predict, validate
from src.lupine_inputs import COUNT, NAMES, Sample
from src.lupine_model import WIDTH
from src.mulberry import Page


def test_modes_endpoints_and_prior_member_decode():
    page = Page(np.arange(6), np.array([1, 1, 1, 1, 1, 1]), ((0, 3), (1, 5), (2, 6)))
    empty = Page(np.arange(6), np.full(6, -1), ())
    r = SimpleNamespace(bits=np.full(6, END, dtype="i"))
    samples = []
    for p in (empty, page):
        a = Layout.make(p)
        n = len(a.position)
        z = np.full((n, 2), -12.0)
        if n:
            z[[1, 4], :] = 3.0
        sample = Sample(a, z, np.zeros((n, 2, len(NAMES)), "i1"), np.zeros(len(COUNT), "i1"))
        samples.append((r, p, sample))
    coefs = {t: np.zeros(WIDTH) for t in ARMS}
    d, err = predict(samples, coefs)
    validate(dict(**d, tags=TAGS, columns=COLUMNS), 2)
    assert err < 1e-10
    assert not d["sizes"][0].any()
    assert d["costs"][1, INDEX] == 2
    assert d["sizes"][1, -1] == 1 and d["sizes"][1, INDEX] == 2
    responses = decode(page.ids, d["word"][1], d["source"][1], d["sizes"][1])
    assert responses[INDEX][0] == responses[INDEX][1] == ((1, 2), (4, 5))
    assert responses[-1][1] == ((1, 2),)
