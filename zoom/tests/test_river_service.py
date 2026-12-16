from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from catboost import CatBoostClassifier

from src.native import extension
from src.river import ANCHOR, LEAD, LOCAL, STATIC, VARIABLE, M, calibration, scales
from src.river_service import (
    QUICK,
    REPLICATE,
    SIMPLE,
    TEACHER,
    Reader,
    compile_tree,
    counted,
    direct,
    fast,
    issues,
    observed,
    options,
)
from src.role_features import summarize


@pytest.mark.parametrize("n", [1, 7, 16, 29, 128, 512])
@pytest.mark.parametrize("words", [0, 1, 3, 21, 29])
def test_local_features(n, words):
    raw = np.random.default_rng(42).standard_normal((5, 32, n), dtype=np.float32).clip(-1, 1)
    raw[4, :, 0] = 0.25
    raw[0, :, -1] = -0.035
    z = np.asarray([101, 1] + [10] * words + [102] + [103] * (29 - words), "i")
    ref = summarize(z, raw).layer("local")
    computed = observed(raw, z)
    np.testing.assert_allclose(computed.T, ref, rtol=2e-6, atol=4e-7)
    for i in [0, n // 2, n - 1]:
        np.testing.assert_array_equal(
            observed(np.ascontiguousarray(raw[..., i : i + 1]), z)[:, 0], computed[:, i]
        )


@pytest.mark.parametrize("depth", [1, 4, 6])
def test_forest(depth):
    rng = np.random.default_rng(8)
    x = rng.standard_normal((500, 48), dtype=np.float32)
    y = (x[:, :5].sum(1) > 0).astype(int)
    model = CatBoostClassifier(
        iterations=36, depth=depth, thread_count=1, verbose=False, allow_writing_files=False
    ).fit(x, y)
    tree = compile_tree(model)
    assert tree.bytes > 0
    inputs = []
    for i, mask in model.get_borders().items():
        if mask:
            z = rng.standard_normal(48, dtype=np.float32)
            for cut in mask[:2]:
                for f in (cut, np.nextafter(np.float32(cut), np.float32(np.inf))):
                    z[i] = f
                    inputs.append(z.copy())
    for y in (x, x[:1], x[:11], x[:17], np.array(inputs, dtype="f")[:512]):
        np.testing.assert_allclose(direct(model, y.T), fast(tree, y.T), rtol=0, atol=1e-14)
    for width, n in [(47, 1), (48, 0), (48, 513)]:
        with pytest.raises(ValueError):
            fast(tree, np.zeros((width, n), dtype="f"))
    x[1, 30] = np.nan
    with pytest.raises(ValueError):
        fast(tree, x.T)


def test_native_rejects_bad_arrays():
    ext = extension("river")
    for item in (-1, 1):
        keys = np.full((2, 6), item, "i")
        with pytest.raises(ValueError):
            ext.Forest(1, keys, np.zeros((2, 6), "f"), np.zeros((2, 64)))
    raw = np.zeros((5, 32, 7), "f")
    for ids in ([], [0], [1, 1], [31], [5, 3]):
        with pytest.raises(ValueError):
            ext.local(raw, np.array(ids, "i"), np.zeros((4, len(ids)), "f"))


def test_symmetric_order():
    calls = list(issues(16, 26, 13))
    assert len(calls) == 26 * 13 * 2
    assert len({k[:3] for k in calls}) == len(calls)
    for a, b in zip(calls, reversed(calls), strict=True):
        assert a[0] + b[0] == 1
        assert a[1:3] == b[1:3]
        assert a[3] + b[3] == 12


def test_query_bag():
    tok = Mock()
    tok.encode.return_value.ids = [14, 12, 4, 11, 12, 11, 14]
    tbl = SimpleNamespace(unk=4, t=tok, name="shimmer", config={"max_length": 5})
    ids, counts = counted(tbl, "?")
    assert tuple(ids) == (11, 12, 14) and tuple(counts) == (2, 2, 1)
    tok.encode.return_value.ids = []
    assert counted(tbl, "")[0].size == 0


def test_execution_menu():
    from src.rapid_service import VARIABLE as OTHER

    menu = options(VARIABLE[:2], OTHER[0])
    assert len(menu) == len(set(menu))
    assert set((SIMPLE, REPLICATE, TEACHER, *QUICK)) <= set(menu)
    assert all(v in menu.values() for v in (STATIC, LOCAL, ANCHOR, *LEAD))
    scale = scales(calibration(np.zeros((1, M))))
    early = SimpleNamespace(reply=lambda s, param: (s, param))
    engine = Reader(early, None, scale, None, None, None)
    assert engine.reply("cold", OTHER[0]) == ("cold", OTHER[0])
