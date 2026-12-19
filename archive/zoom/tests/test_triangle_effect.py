from dataclasses import asdict, replace

import numpy as np
import pytest

from experiments.triangle_cases import Chain
from src.triangle_effect import Triple, compare, effects, fingerprint, paired, samples, totals


def fixture():
    c = Chain(
        "test",
        "test1",
        0,
        2,
        "progress",
        ("a", "b", "c", "d"),
        (6,) * 4,
        tuple(dict(text=x, generated=1) for x in ("hello", "one", "two", "end")),
        ((104, 0), (160, 97), (171, 150), (124, 0)),
    )
    assert [v.affected for v in c.events] == [False, True, True, False]
    steps = []
    for s, (event, request) in enumerate(zip(c.events[:3], c.answers[:3], strict=True)):
        source = dict(**request, inputs=event.prompt, seconds=0.1, exposure=event.local)
        steps.append(
            dict(legacy=source, revised=dict(source, text="change") if s == 2 else dict(source))
        )
    return c, dict(
        name=c.name, data=fingerprint(asdict(c)), steps=steps, checksum=fingerprint(steps)
    )


def test_replay_preserves_excluded_steps():
    c, record = fixture()
    q = list(compare(c, record))
    assert q[-1].text == ("end",) * 3
    assert q[2].changes == (False, True, True)
    assert totals(q) == dict(
        n=4, affected=2, checked=3, archive_changes=0, mask_changes=1, net_changes=1
    )
    assert totals(list(compare(c, None)))["mask_changes"] == 0


@pytest.mark.parametrize(
    "kind", ("data", "short", "checksum", "shape", "name", "time", "control", "generated")
)
def test_invalid_reports(kind):
    c, row = fixture()
    if kind == "data":
        c = replace(c, role="new")
    elif kind == "name":
        row["name"] = "changed"
    elif kind == "short":
        row["steps"].pop()
    elif kind == "shape":
        row["steps"][2]["legacy"]["exposure"] = 60
    elif kind == "time":
        row["steps"][2]["legacy"]["seconds"] = 0
    elif kind == "generated":
        row["steps"][2]["legacy"]["generated"] = 7
    elif kind == "control":
        row["steps"][0]["revised"]["text"] = "different"
    row["checksum"] = fingerprint(row["steps"]) if kind != "checksum" else "0"
    with pytest.raises(ValueError):
        list(compare(c, row))


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("keep", [False, True])
def test_clustered_pair_preserves_whole_units(seed, keep):
    ys = np.random.default_rng(seed).random((7, 3))
    group = np.array([1, 1, 1, 3, 7, 9, 9])
    universe = [1, 3, 7, 9] if keep else [1, 2, 3, 7, 8, 9]
    out = paired(group, ys, population=universe, seed=seed, reps=100)
    check = []
    for draw in samples(len(universe), seed, 100):
        subset = [
            i
            for k, n in zip(universe, draw, strict=True)
            for i in list(np.flatnonzero(group == k)) * n
        ]
        if subset:
            check.append(ys[subset].mean(0))
    np.testing.assert_allclose(
        out, np.quantile(check, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3], axis=0).T, atol=1e-14
    )


def test_control_delta_excludes_archive_change():
    t = Triple(True, True, ("old", "check", "fix"), (1, 1, 1))
    other = Triple(False, False, ("initial",) * 3, (4, 4, 4))
    values = np.array([[[1.0, 0.0, 0.5], [1.0, 1.0, 1.0]], [[1, 1, 1], [0, 0, 0]]])
    results = list(effects({}, [("a", t), ("b", other)], [5, 7], values))
    a, b = results
    assert a["change"] == 0.25 and a["net"] == -0.25 and a["drift"] == -0.5
    assert a["higher"] == 1 and a["lower"] == 0
    assert b["change"] == b["net"] == b["drift"] == 0.0
    with pytest.raises(ValueError):
        list(effects({}, [("a", t), ("a", other)], [5, 7], values))


def test_nonempty_and_valid():
    with pytest.raises(ValueError):
        paired([1], [[1.0]], population=[2, 3])
    with pytest.raises(ValueError):
        paired([1, 2], [[1.0], [np.nan]])
    with pytest.raises(ValueError):
        paired([1], [[1.0], [1.0]])
    with pytest.raises(ValueError):
        totals([])
    assert paired([3, 3], [[1.0], [0.0]]) == [("",) * 4]
