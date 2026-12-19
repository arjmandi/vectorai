import numpy as np
import pytest

from src.conda_four import check_records, evaluate, paired, projected, tables, weighted_draws


def samples():
    rng = np.random.default_rng(108)
    raw = []
    for p in range(10):
        for j in range(2):
            for e in range(4 if j == 0 else p % 3 + 1):
                raw.append(
                    dict(
                        PassageID=p,
                        QuestionID=j,
                        PassageEditID=e,
                        label=["yes", "no", "Don’t know", "unsupported"][e],
                    )
                )
    rng.shuffle(raw)
    y = rng.integers(0, 3, size=(len(raw), 4, 6))
    return raw, y


def test_complete_only_even_for_pairs():
    raw, y = samples()
    layout = tables(raw)
    out = evaluate(layout, y)
    assert np.array_equal(out, check_records(raw, y))
    assert np.all(layout["count"][:, 1:] == 1) and not out[:, :, :, 1].any()
    y[:] = 0
    for i, r in enumerate(raw):
        if r["PassageEditID"] in (1, 2):
            y[i] = r["PassageEditID"]
    z = evaluate(layout, y)
    assert np.all(z[:, :, :, 2:4] == 1)
    assert not z[:, :, :, 4].any()
    with pytest.raises(ValueError):
        tables(raw + [dict(raw[0])])


def test_pooled_weights_and_reselection():
    raw, y = samples()
    layout = tables(raw)
    a = evaluate(layout, y)
    c = layout["count"]
    methods = {"gradient": [0], "direct": [1], "strongest": [1, 2, 3, 4, 5]}
    x = paired(c, a, methods, 100, block=3)
    assert x == paired(c, a, methods, 100, block=5)
    assert len(x) == 40
    for r in x:
        assert r["family_lo"] <= r["lo"] <= r["hi"] <= r["family_hi"]
    sums = projected(c, a, np.repeat(np.arange(1, 6), 2), list("abcdef"), methods)
    for r in sums:
        if r["metric"] != "accuracy":
            assert r["bound_pp"] == 0 and r["pct"] == r["equal_pct"]


def test_aggregation_exact_and_overflow_protected():
    rng = np.random.default_rng(451)
    v = rng.integers(0, 30, size=(16, 3, 20), dtype=np.uint8)
    w = rng.integers(0, 400, size=(20, 16)).astype("f")
    x = weighted_draws(w, v)
    assert np.array_equal(x, np.einsum("ni,iaj->naj", w.astype("i8"), v))
    with pytest.raises(ValueError):
        weighted_draws(w * 100000, v)
