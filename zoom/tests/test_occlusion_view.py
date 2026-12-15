from types import SimpleNamespace

import numpy as np
import pytest

from src.edge_data import Article, Mention
from src.edge_reader import Packed
from src.occlusion import DEPTHS, THRESHOLD, cases
from src.occlusion_field import Source
from src.occlusion_scores import accounts, align, metrics, targets
from src.occlusion_view import SCHEMES, combine, opportunities


def docs():
    block = Packed(
        tuple(range(10)),
        ((1,), (2, 4), (), (5,), (8,)),
        (-1, 0, 0, 0, 1, 1, 2, 2, 2, -1),
        10,
    )
    groups = tuple(
        tuple(Mention(block.lines[i], 0, 1, "LOC", "x") for i in g) for g in block.locations
    )
    a = Article("article", (), groups)
    return a, block


def panel(seed):
    a, b = docs()
    rng = np.random.default_rng(seed)
    scores = rng.uniform(-12, 12, size=(20, 96)).astype("f")
    signal = Source(
        np.arange(3),
        rng.random((3, 5, 12, 4, 2)),
        rng.random((3, 20)),
    )
    return opportunities(a, b, scores, signal, 0, 12), b, scores


def test_separated_fields():
    p, b, raw = panel(3)
    calls = cases(b)
    want = [np.flatnonzero(raw[x.rows].ravel() > -7) for x in calls]
    assert np.diff(p.ptr).tolist() == [len(x) for x in want]
    for k, x in enumerate(calls):
        ids = p.keys[p.ptr[k] : p.ptr[k + 1]]
        np.testing.assert_array_equal(ids, (x.rows[want[k] // 96] + 12) * 96 + want[k] % 96)
        np.testing.assert_array_equal(p.raw[p.ptr[k] : p.ptr[k + 1]], raw.ravel()[ids - 12 * 96])
        assert p.costs["pairs"][k] == len(x.rows)
    for name in SCHEMES:
        keys, values = p.matrix(name)
        assert values.shape == (len(p.keys), len(keys))
        assert not any(key.startswith("motion.") for key in keys) or name in ("motion", "field")
        assert values.dtype == np.float32
        assert p.matrix(name, p.raw)[1].shape[1] == len(keys) + 4
    q = combine([p, p]).check()
    np.testing.assert_array_equal(q.add(np.ones(len(q.keys))), np.diff(q.ptr))
    np.testing.assert_array_equal(q.raw, np.tile(p.raw, 2))
    with pytest.raises(ValueError):
        p.matrix("plain", p.raw[:3])
    with pytest.raises(KeyError):
        p.matrix("impossible")


@pytest.mark.parametrize("seed", range(9))
def test_scores_and_outside(seed):
    p, b, raw = panel(seed)
    rng = np.random.default_rng(23 + seed)
    stored = {}
    calls = cases(b)
    labels = {}
    for d in DEPTHS:
        allids = []
        values = []
        positives = []
        for x in calls:
            old = raw[x.rows]
            changed = old + rng.normal(0, 6, old.shape)
            i, j = np.nonzero((old > -7) | (changed > THRESHOLD))
            keys = (x.rows[i] + 12) * 96 + j
            allids.append(keys)
            values.append(changed[i, j])
            positives.append(set(keys[changed[i, j] > THRESHOLD]))
        stored[f"k{d}"] = np.concatenate(allids)
        stored[f"z{d}"] = np.concatenate(values)
        stored[f"p{d}"] = np.r_[0, np.cumsum(list(map(len, allids)))]
        labels[d] = positives
    ref = targets(p, stored)
    for d in DEPTHS:
        plan = rng.random(p.size) < 0.4
        flips = (ref.margins[d] > THRESHOLD) != (p.raw > THRESHOLD)
        q = accounts(p, ref, flips, plan, d)
        for k in range(p.size):
            keys = p.keys[p.ptr[k] : p.ptr[k + 1]]
            before = set(keys[raw.ravel()[keys - 12 * 96] > THRESHOLD])
            after = labels[12][k]
            estimate = labels[12 if plan[k] else d][k]
            assert q["truth"][k] == len(after ^ before)
            assert q["called"][k] == len(estimate ^ before)
            assert q["correct"][k] == len((after ^ before) & (estimate ^ before))
            assert q["errors"][k] == len(after ^ estimate)
            assert q["kept"][k] == len(after & estimate)
            assert q["returned"][k] == len(estimate)
            assert q["exact"][k] == (estimate == after)
        if d == 12:
            assert metrics(q)["f1"] == 1
            assert metrics(q)["em"] == 1
            assert metrics(q)["output_f1"] == 1
    assert ref.outside[12].sum() > 0
    with pytest.raises(ValueError):
        accounts(p, ref, np.zeros(3, bool), np.ones(3, bool))


def test_unscored_input():
    with pytest.raises(KeyError):
        align(np.arange(4), np.arange(3), np.ones(3))
    with pytest.raises(ValueError):
        align(np.arange(2), np.arange(3)[::-1], np.ones(3))
    a, b = docs()
    with pytest.raises(ValueError):
        opportunities(a, b, np.zeros((20, 96)), SimpleNamespace(lines=np.arange(4)), 0, 0)
