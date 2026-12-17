from unittest.mock import Mock

import numpy as np
import pytest

from src.guten_features import BASIC, CONTEXT, PREFIXES, SOURCES, feature_rows


def inputs():
    rng = np.random.default_rng(4307)
    a = np.broadcast_to(np.arange(32), (3, 32))
    left = a * 70
    data = dict(
        ids=a,
        parent=a // 2,
        start=a // 2 * 140,
        stop=(a // 2 + 1) * 140,
        left=left,
        right=left + 70,
        lo=left,
        hi=left + 70,
        peak=left + 1,
        locus=left + 2,
        full=a[:, :20],
    )
    for names, prefix in (
        (BASIC + CONTEXT, "wide"),
        (("bm25", "dense", "field", "alone", "mix", "rank"), "local"),
    ):
        for name in names:
            key = prefix + "_" + name
            data[key] = rng.normal(size=a.shape)
            data[key + "_rank"] = rng.uniform(1, 32, size=a.shape)
    for name in ("margin", "raw", "cross", "modern"):
        data["reply_" + name] = rng.normal(size=a.shape)
    data["reply_whole"] = rng.normal(size=(3, 20))
    z = np.zeros_like(a)
    data["coords"] = np.stack((left + 1, left + 3, z, z, z + 1, z + 7, z + 90, z + 99), axis=-1)
    data["other"] = rng.uniform(size=(3, 32, 28))
    data["starts"] = rng.uniform(size=(3, 32, 8, 3)) * 0.11
    return data


@pytest.mark.parametrize("kind", SOURCES)
def test_independent(kind):
    data = inputs()
    original = feature_rows(data, kind)
    d = {k: v[:1] for k, v in data.items()}
    solo = feature_rows(d, kind)
    assert np.array_equal(solo.x, original.x[:1])
    assert np.array_equal(solo.edges, original.edges[:1])
    assert solo.x.shape[:2] == (1, 32)
    assert "whole" in solo.names if kind not in ("read", "initial") else "whole" not in solo.names
    if kind == "blind":
        assert not any("peak" in name or "field" in name or "locus" in name for name in solo.names)
    if kind == "hidden":
        assert "margin" in solo.names and "left" not in solo.names
        assert np.array_equal(solo.anchor, d["peak"])


@pytest.mark.parametrize("count", PREFIXES)
def test_query_prefix(count):
    data = inputs()
    saved = feature_rows(data, "read")
    for k in ("full", "reply_whole", "reply_cross", "reply_modern"):
        data[k] = Mock()
    for k in ("reply_raw", "reply_margin", "coords", "other", "starts"):
        data[k] = data[k][:, :count].copy()
    new = feature_rows(data, "read", count)
    assert saved.names == new.names
    assert np.array_equal(saved.x[:, :count], new.x)
    assert np.array_equal(saved.anchor[:, :count], new.anchor)
    assert np.array_equal(saved.edges[:, :count], new.edges)


def test_opening_only():
    data = inputs()
    a = feature_rows(data, "initial")
    for k in [k for k in data if k.startswith("reply_")] + ["full", "coords", "other", "starts"]:
        del data[k]
    b = feature_rows(data, "initial")
    assert a.names == b.names and np.array_equal(a.x, b.x)
    assert np.array_equal(a.anchor, data["peak"])


def test_bad_request():
    data = inputs()
    for args in (("bad", 32), ("all", 1), ("read", 3)):
        with pytest.raises(ValueError):
            feature_rows(data, *args)
    data["coords"][:, :, 0] = -1
    with pytest.raises(ValueError):
        feature_rows(data, "all")
