"""Independent equivalence of physical continuation indices and an ordinary full forward plan."""

from dataclasses import replace

import numpy as np
import pytest

from src.focus_path import Focus, accounting, pack
from src.inside_service import Schedule, bill, features, remaining


def data(seed=1):
    g = np.random.default_rng(seed)
    work, logs = [], []
    for i in range(13):
        before = int(g.integers(3, 60))
        n = int(g.integers(1, 240))
        start = int(g.integers(0, 30))
        ids = np.r_[101, g.integers(104, 10000, before - 2), 102, g.integers(104, 20000, n), 102]
        ty = (np.arange(len(ids)) >= before).astype("i")
        work.append((ids, ty, [(before, before + n, i % 8, start)]))
        logs.append(g.normal(size=(start + n + 7, 2)).astype("f"))
    return work, logs, pack(work, logs, Focus())


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("width", [0, 1, 16, 24, 32, 64, 96])
def test_gather(seed, width):
    layer = 4 + 2 * (seed % 3)
    policy = Schedule(layer, "input", 4, width, "strong", 9, 2)
    work, logs, layout = data(seed)
    ix = np.random.default_rng(seed + 90).choice(len(work), 1 + seed % len(work), replace=False)
    ix.sort()
    guesses = features(layout, logs)
    assert (guesses[:, 0] == 0).all()
    r, p, w, c = remaining(layout, guesses, ix, policy.cut())
    ref = pack([work[i] for i in ix], [logs[i] for i in ix], policy.cut())
    np.testing.assert_array_equal(r, ref.regions)
    if width:
        np.testing.assert_array_equal(p[layer][0], ref.cuts[layer][0])
        np.testing.assert_array_equal(p[layer][1], ref.cuts[layer][1])
        assert c == pytest.approx(ref.fraction.sum())
        assert w == ref.shapes[-1]
    else:
        assert not p and c == 0 and w == layout.ids.shape[1]
    for j in range(len(ix)):
        row = r[j]
        b, a, d, h = row[1:]
        actual = (
            np.take(layout.ids[ix[j]], p[layer][0][j, : a + 1])
            if width
            else layout.ids[ix[j], : a + 1]
        )
        assert actual[0] == 101 and actual[b - 1] == actual[-1] == 102
        np.testing.assert_array_equal(
            actual[b:a],
            work[ix[j]][0][b + h - layout.regions[ix[j], 4] : a + h - layout.regions[ix[j], 4]],
        )
        assert d == ix[j] % 8
    invoice = bill(layout, policy, len(ix), w, c)
    assert invoice["pairs"] == len(work)
    assert invoice["exited"] + invoice["remaining"] == len(work)
    assert invoice["forecast"] > 0
    assert invoice["states"] == layer * layout.ids.size + len(ix) * (12 - layer) * w
    assert invoice["raw"] == sum(len(v[0]) for v in work)
    assert invoice["peak"] == layout.ids.size


@pytest.mark.parametrize("width", [16, 32, 96])
@pytest.mark.parametrize("layer", [4, 6, 8])
def test_no_exits(width, layer):
    work, logs, layout = data(width + layer)
    p = Schedule(layer, "token", 16, width, "never", 0, 0)
    prior = features(layout, logs)
    _, _, w, c = remaining(layout, prior, np.arange(len(work)), p.cut())
    invoice = bill(layout, p, len(work), w, c)
    full = accounting(pack(work, logs, p.cut()))
    for key, v in full.items():
        assert invoice[key] == pytest.approx(v)
    all_exit = bill(layout, p, 0, 0, 0.0)
    assert all_exit["final"] == 0 and all_exit["exited"] == len(work)
    assert all_exit["linear"] == 12 * layer * layout.ids.size


def test_rejections():
    _, logs, layout = data()
    p = Schedule(4, "joint", 8, 48, "never", 0, 0)
    assert p.file() == "future-4-joint-8.safetensors"
    for choice in (
        dict(layer=1),
        dict(kind="none"),
        dict(epoch=9),
        dict(width=0),
        dict(way="always"),
        dict(way="maybe"),
        dict(way="strong", threshold=np.nan),
    ):
        with pytest.raises(ValueError):
            replace(p, **choice)
    y = features(layout, logs)
    for indices in ([1, 1], [9, 7], [-1], [13], [], [0.9]):
        with pytest.raises(ValueError):
            remaining(layout, y, indices, p.cut())
    with pytest.raises(ValueError):
        remaining(layout, y[:, :-1], [0], p.cut())
    with pytest.raises(ValueError):
        features(layout, logs[:-1])
    with pytest.raises(ValueError):
        features(layout, [np.zeros((1, 2))] * len(logs))
    with pytest.raises(ValueError):
        bill(layout, p, 1, 0, 0.0)
