import numpy as np
import pytest

from src.response_audit import address
from src.response_cross import (
    ALL,
    budget,
    compare,
    direction,
    key,
    menu,
    rates,
    score,
    verify_shared,
)
from src.response_display import Method, methods


def test_cross_includes_same_writer_only():
    fields = menu()
    assert len(set(fields).intersection(methods())) == 48
    assert len([r for r in fields if r.address == ALL and r.reader != ALL]) == 24
    assert len([r for r in fields if r.address != ALL and r.reader == ALL]) == 24
    assert set(r.format for r in fields if r.address == r.reader == ALL) == {
        "packed",
        "means",
        "center",
        "means64",
        "center64",
    }
    assert key("fixed_slope256", ALL) == ALL


def test_charged_at_point_of_use():
    a, b = "direct256", "direct"
    source = budget(Method(a, ALL, b, "packed"), 150000, 1000, 820)
    query = budget(Method(a, b, ALL, "packed"), 150000, 1000, 820)
    assert source["live_bytes"] == query["write_bytes"] == 399360
    assert source["write_bytes"] == query["live_bytes"] == 150000 * 1536
    assert source["passage_bytes"] == query["passage_bytes"] == 820 * 192
    assert source["write_pairs"] == 150 * query["read_pairs"] == 150000**2 * 12
    assert source["resident"] == 399360 + 820 * 192


def test_decomposition_keeps_spread_separate():
    x = np.array([[10.0, 1.0], [10.0, -1.0]])
    offset = x + 1000
    a = compare(x, offset)
    assert a["common"] == 200 and a["within"] == 2
    assert rates(a)["centered_error_pct"] == 0 and rates(a)["relative_pct"] > 100
    collapse = np.repeat(x.mean(0, keepdims=True), 2, axis=0)
    z = rates(compare(x, collapse))
    assert z["relative_pct"] < 10 and z["centered_error_pct"] == 100


def test_code_formation_and_precision():
    rng = np.random.default_rng(411)
    source = rng.normal(size=(600, 384))
    request = rng.normal(size=(10, 384))
    rot = np.eye(384, dtype="f")
    code = address(source, rot)
    stats = direction(source, code, rot)
    assert stats["distinct"] == len(source)
    assert 0 < stats["total_error"] < stats["within"]
    assert direction(source[:12], np.repeat(code[:1], 12, axis=0), rot)["distinct"] == 1
    for fmt in ("means", "center", "means64", "center64"):
        x = score(Method(ALL, ALL, ALL, fmt), {ALL: source}, {ALL: request}, {ALL: code}, rot)
        s = source if fmt.endswith("64") else source.astype("f").astype("d")
        q = request.copy()
        if fmt.startswith("center"):
            q -= s.mean(0)
            s = s - s.mean(0)
        expected = (q @ s.T) / np.outer(np.linalg.norm(q, axis=1), np.linalg.norm(s, axis=1))
        np.testing.assert_allclose(x, expected, rtol=0, atol=2e-15)


def test_order_release_and_cost_are_distinct_checks():
    original = dict(labels=np.array(["test"]), orders=np.arange(32)[None, None, :])
    for s, k in (("short", 3), ("long", 4)):
        original[s + "_release"] = np.array([2, 10, 19])
        original[s + "_cost"] = np.arange(k)[None, None, :]
        original[s + "_stop"] = np.array([0, 3])
    assert verify_shared(original, original) == dict(shared=1, ordinals=32, budgets=7, entries=6)
    for k in ("short_release", "orders", "long_cost"):
        changed = {key: v.copy() for key, v in original.items()}
        changed[k].flat[-1] += 1
        with pytest.raises(ValueError):
            verify_shared(original, changed)
