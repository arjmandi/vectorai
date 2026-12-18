from types import SimpleNamespace

import numpy as np
import pytest

from src.caraway_scope import END, WIDE
from src.kapok import ARMS, MODES, Bank
from src.kapok_features import SINGLE, Witness, features
from src.kapok_inputs import Batch
from src.mulberry import Page
from src.oregano_field import Law


def synthetic(seed):
    rng = np.random.default_rng(seed)
    windows = np.array([[0, 6], [1, 8], [0, 9], [0, 0], [3, 9]], "i")
    lengths = np.diff(windows, axis=1).ravel()
    positions = np.concatenate([np.arange(a, b) for a, b in windows])
    sizes = np.array([1, 1, 1, 3, 1, 2, 1, 0, 1], "i")
    costs = sizes[positions]
    ptr = np.cumsum([0, *lengths], dtype="i")
    data = np.zeros((len(windows), 6), "i")
    data[:, :2] = windows
    for j, (a, b) in enumerate(windows):
        if b > a:
            data[j, 2:4] = [sizes[a:b].sum() + 6, 5]
    base = dict(data=data, ptr=ptr, sizes=costs)
    words = "The car and bus . car and bus .".split()
    bits = np.zeros(len(words), "u1")
    bits[[4, 8]] = END
    bits[1] = WIDE
    p = SimpleNamespace(
        w=words,
        ids=np.arange(len(words)),
        bits=bits,
        chosen=np.arange(len(windows)),
        a=data[:, 0],
        b=data[:, 1],
        loc=rng.random((len(data), 3)),
        cuts=np.array([66, 94, 130]),
        features=rng.normal(size=(len(data), 130)),
        s={"title": "cars", "question": "Which vehicles are named?"},
        info=base,
    )

    def score(heads, empty):
        return dict(
            **base,
            score=rng.normal(size=(len(positions), heads)).astype("f2"),
            null=rng.normal(size=(len(windows), empty)).astype("f2"),
        )

    r = [score(2, 2) for _ in MODES]
    t = [SimpleNamespace(info=score(4, 11)) for _ in ARMS]
    return p, r, t


@pytest.mark.parametrize("seed", range(3))
def test_scalar(seed):
    p, r, t = synthetic(seed)
    b = Bank.make(p, r, t)
    names, x, outer = features(p, r, t, b)
    w = Witness.make(p, b)
    page = Page.from_reader(p)
    batch = Batch.make([(names, x, outer, b.support)] * 2).validate()
    assert len(names) == 213 and len(batch.x) == 2 * len(b.counts) and len(batch.digest()) == 64
    for i, rec in enumerate(t):
        law = Law.from_reader(page, rec)
        for j in range(len(x)):
            answers = []
            for crop in w.win[w.index == j]:
                a, z = law.ptr[crop : crop + 2]
                positions = law.position[a:z]
                unit = b.unit(j)
                pairs = positions.searchsorted(np.asarray(unit) - [0, 1]) + a
                v, score, _ = law.score(crop, pairs)
                assert v == unit
                answers.append(score)
            assert np.isclose(x[j, names.index(ARMS[i] + "_margin")], max(answers), atol=2e-6)
    for j in range(len(x)):
        totals = []
        for crop in w.win[w.index == j]:
            add = p.info["ptr"][crop] - p.info["data"][crop, 0]
            vals = []
            for rec in r:
                vals.append(
                    np.mean(
                        [
                            float(rec["score"][add + a, 0])
                            + float(rec["score"][add + z - 1, 1])
                            - rec["null"][crop].astype(float).sum()
                            for a, z in b.unit(j)
                        ]
                    )
                )
            totals.append([*vals, np.mean(vals)])
        margin = [x[j, names.index(k + "_margin")] for k in SINGLE]
        np.testing.assert_allclose(margin, np.max(totals, axis=0), atol=2e-6)
    assert np.array_equal(batch.column("parts")[: len(b.counts)], b.counts)
