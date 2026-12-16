from dataclasses import replace

import numpy as np
import pytest

from experiments.beacon_grade import grades
from src import beacon_record as store
from src.beacon import (
    COST,
    FIELDS,
    agreement,
    classes,
    coordinate_table,
    full_fees,
    input_audit,
    locate,
    observation,
    outcomes,
    picks,
    profile,
    validate_paid,
    visible_only,
)
from src.rank_forecast import opening


def example(seed=0, n=12):
    r = np.random.default_rng(seed)
    shape = (n, 8)
    head = r.normal(size=(*shape, 6))
    head[:, :, 0] = 0
    head[:, :, 1] = 1
    y = dict(
        prior=-np.sort(r.normal(size=shape), axis=1),
        question=r.integers(1, 80, n),
        lengths=r.integers(8, 380, shape),
        head=head,
        initial=r.integers(20, 30000, shape),
        last=r.integers(10, 10000, shape),
        starts=np.zeros(shape, int),
        ends=r.integers(1, 28, shape),
        lead=r.integers(0, 20, n),
    )
    raw = r.normal(size=(*shape, 7))
    raw[:, :, 0] = 0
    raw[:, :, 1] = r.integers(1, 28, shape)
    raw[:, :, 5] = 1
    raw[:, :, 6] = full_fees(y)
    return observation(y), validate_paid(y, raw)


@pytest.mark.parametrize("seed", range(30))
def test_formulas(seed):
    y, z = example(seed)
    raw = y["head"]
    rank = picks(y, z)
    proposed = locate(y)
    assert np.array_equal(rank[:, 0], proposed)
    coords = coordinate_table(y, z)
    groups = classes(y)
    for i, m in enumerate(rank):
        assert m[0] == (y["prior"][i] + 2 * raw[i, :, 2] + 0.15 * raw[i, :, 3]).argmax()
        assert groups[i] == 4 * m[0] + sum(y["ends"][i, m[0]] > c for c in (4, 12, 24))
        for j, c in enumerate(COST):
            if c:
                value = y["prior"][i, :c] + 1.5 * (z[i, :c, 2] - 0.5 * z[i, :c, 3])
                assert m[j] == value.argmax()
            assert coords[i, j].tolist() == [
                m[j],
                0,
                int(z[i, m[j], 1]) if c else y["ends"][i, m[j]],
            ]
    hit = agreement(y, z)
    assert hit[:, -1].all() and (np.diff(hit[:, 1:].astype(int), axis=1) >= 0).all()
    ids = np.arange(len(rank) * 8).reshape(-1, 8)
    archived = np.stack((ids, opening(y)), axis=1)
    assert not any(input_audit(y, ids, z, archived, coords).values())
    coords[1, 2, 2] += 1
    assert input_audit(y, ids, z, archived, coords)["changed_2"] == 1


@pytest.mark.parametrize("seed", range(10))
def test_grades(seed):
    rng = np.random.default_rng(seed)
    n = 21
    y, raw = example(seed, n)
    scores = rng.random((n, 8, 2))
    ids = np.arange(n)
    passage = rng.integers(0, 10, n)
    src = passage[:, None] == np.arange(8)
    report = outcomes(y, raw, scores, src, ids // 3)
    r = picks(y, raw)
    for j in range(5):
        assert np.array_equal(report.f1[:, j], scores[ids, r[:, j], int(j > 0)])
        assert np.array_equal(report.source[:, j], r[:, j] == passage)
    late, hard = profile(y, src)
    assert np.array_equal(late, (passage >= 3) & (passage < 8))
    assert np.array_equal(hard, (opening(y)[:, 3:] == passage[:, None]).any(1))
    assert np.array_equal(report.flags()[:, 2:], np.column_stack((late, hard)))
    x = report.differences()
    assert np.all(x[:, -1] == 0)
    assert np.array_equal(x[:, :, 3], x[:, :, 0] * hard[:, None])
    with pytest.raises(ValueError):
        replace(report, f1=-report.f1).validate()
    with pytest.raises(ValueError):
        profile(y, np.ones((n, 8)))


def test_interface():
    y, z = example()
    with pytest.raises(ValueError):
        observation(dict(y, labels=z))
    blank = visible_only(dict(y, labels=z))
    assert set(blank) == set(FIELDS)
    for k in FIELDS:
        with pytest.raises(ValueError):
            observation({a: b for a, b in y.items() if a != k})
    z[:, :, 6] += 1
    with pytest.raises(ValueError):
        validate_paid(y, z)
    with pytest.raises(ValueError):
        observation(dict(y, head=y["head"][:, :, :4]))
    with pytest.raises(ValueError):
        observation(dict(y, prior=-y["prior"]))


def test_archive(tmp_path, monkeypatch):
    y, z = example()
    monkeypatch.setattr(store, "HOME", tmp_path)
    ids = np.arange(len(z) * 8).reshape(-1, 8)
    name = "part1"
    result = store.store_observations(name, y, z, ids, np.arange(len(z)))
    receipt = dict(panel=name, **result)
    assert set(store.read(name, "open", receipt)) == set(FIELDS)
    assert store.read(name, "index", receipt)["ids"].shape == ids.shape
    assert store.store_observations(name, y, z, ids, np.arange(len(z))) == result
    with pytest.raises(ValueError):
        store.read(name, "open", dict(receipt, open_sha=""))
    with pytest.raises(FileExistsError):
        store.record(name, "open", dict(y, lead=y["lead"] + 1))
    with pytest.raises(ValueError):
        store.target("bad", "open")


def test_letters():
    y, z = example(n=1)
    z[:, :, 1] = 7
    y["ends"][:] = 4
    data = grades(y, z, ["east to west"] * 8, np.arange(8)[None], [["east"]])
    assert np.array_equal(data[:, :, 0], np.ones((1, 8)))
    assert np.allclose(data[:, :, 1], 2 / 3)
    z[0, 0, 1] = 5
    with pytest.raises(ValueError):
        grades(y, z, ["east to west"] * 8, np.arange(8)[None], [["east"]])
