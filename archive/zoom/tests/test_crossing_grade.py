from types import SimpleNamespace

import numpy as np
import pytest

from experiments.crossing_grade import agreement_check, inventory, labels


def sample():
    ids = np.array([np.arange(8), np.arange(8)[::-1]])
    ix = np.array([1, 0])
    data = SimpleNamespace(
        queries=["  a   Cat", "A cat"],
        ids=["a", "b"],
        docs=["one two"] * 8,
        labels=np.array([5, 2]),
        title=["paper"] * 8,
        refs=[["two"], ["one"]],
        cluster=np.array([10, 12]),
    )
    a = np.zeros((2, 8, 5, 2), np.float32)
    a[0, :, 0, :] = 1
    a[1, :, 4, :] = 1
    t = dict(grade=a, source=data.labels[ix, None] == ids, cluster=np.array([1, 0]))
    y = dict(starts=ids * 0, ends=3 + ids * 0)
    raw = np.tile([4, 7, 5, 2, 1, 1, 7], (2, 8, 1))
    return y, raw, data, ids, ix, t


def test_reproduction():
    args = sample()
    f, source, groups, tab = labels(*args)
    assert tab == dict(spans=32, whitespace=0, max_rounding=0.0)
    assert list(groups) == [1, 0]
    assert inventory(args[2]) == dict(
        questions={"a cat"}, source_passages={"one two"}, source_titles={"paper"}
    )
    reference = [
        dict(window="full", positive=j, pairs=m, gap=1, peak=4, f1=0.5, prior=0.5, agree=0)
        for j, m in enumerate([14, 2])
    ]
    assert agreement_check(*args[:2], f, source, reference) == 0.0
    for k in ("pairs", "gap", "peak", "f1", "prior", "agree"):
        with pytest.raises(ValueError):
            agreement_check(*args[:2], f, source, [reference[0], {**reference[1], k: 999}])


@pytest.mark.parametrize("kind", ["source", "cluster", "grade", "order", "text", "start", "id"])
def test_changed_record(kind):
    y, raw, data, ids, ix, t = sample()
    if kind == "order":
        ix[:] = 1
    elif kind == "text":
        data.docs[3] = "one too"
    elif kind == "start":
        raw[1, 2, 0] = 7
    elif kind == "id":
        ids[0, 2] = 8
    elif kind == "source":
        t["source"][0, 0] = True
    else:
        t[kind].flat[0] = 0
    with pytest.raises(ValueError):
        labels(y, raw, data, ids, ix, t)
