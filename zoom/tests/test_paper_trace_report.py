import numpy as np

from src.paper_trace_report import between, compared, draw, intervals, point


def test_paired_draws_same_paper_all_levels():
    rng = np.random.default_rng(92)
    x = rng.normal(size=(8, 4, 3))
    x[:, 1] = x[:, 0] + 4
    x[:, :, 2] = x[:, :, 0] + 2
    y = draw(x, 936, 500)
    assert np.allclose(y[:, 1] - y[:, 0], 4)
    assert np.allclose(y[..., 2] - y[..., 0], 2)
    assert np.allclose(y[0], x.mean(0))
    assert np.allclose(y, draw(x, 936, 500))


def test_reselection():
    x = np.asarray(
        [
            [[7, 9, 10], [4, 2, 9], [1, 8, 2]],
            [[7, 9, 10], [4, 1, 1], [9, 9, 2]],
            [[9, 6, 9], [8, 1, 9], [2, 2, 4]],
        ],
        float,
    )
    items = list(compared(x, ("selected", "a", "b"), ("selected",), ("a", "b"), {}))
    k = {(v["control"], v["level"]): v for v in items}
    assert k["best_fixed", "macro"]["pick"] == "a"
    assert k["best_fixed", "short"]["lo"] < 0
    assert k["best_per_width", "short"]["pick"] == "a|b|a"
    assert k["best_per_width", "medium"]["delta"] == 1
    assert k["best_per_width", "macro"]["delta"] < k["best_fixed", "macro"]["delta"]
    for row in items:
        assert row["family_lo"] <= row["delta"] <= row["family_hi"]


def test_symmetric_reproduction_and_macro():
    rng = np.random.default_rng(55)
    x, y, z = rng.normal(size=(3, 101, 3))
    assert np.allclose(point(x - y), point(x - z) + point(z - y))
    f = list(intervals({}, "a", "b", x, y))
    g = list(intervals({}, "b", "a", y, x))
    assert len(f) == len(g) == 4
    for a, b in zip(f, g, strict=True):
        assert np.isclose(a["family_lo"], -b["family_hi"])
        assert np.isclose(a["lo"], -b["hi"])


def test_reference_groups():
    data = {
        "row": np.arange(10),
        "source": np.arange(10) % 2,
        "coverage": np.ones((10, 3, 2), int) * 10,
        "rl": np.zeros((10, 8, 3)),
        "generation": np.zeros((10, 2, 3, 2)),
    }
    data["coverage"][:6, 1, 0] = 4
    data["coverage"][6:, 1, 0] = 5
    data["rl"][6:, 0, 1] = 0.4
    data["generation"][:, 1, 1, 1] = 0.1
    t = list(between(data))
    assert len(t) == 12
    first = next(
        r
        for r in t
        if r["method"] == "selected"
        and r["first"] == "at_least_half"
        and r["control"] == "qwen_length"
    )
    assert first["n_first"] == 4 and first["n_second"] == 6
    assert first["delta"] == 40
    assert first["hi"] == first["lo"]


def test_competitor_groups_have_unique_keys():
    from src.paper_trace import DIRECT, METHODS, PROMPTS

    names = (*METHODS, *PROMPTS)
    x = np.arange(6 * len(names)).reshape(2, len(names), 3).astype(float)
    rows = [r for g in (DIRECT, PROMPTS) for r in compared(x, names, ["selected"], g, {})]
    assert len(set((r["control"], r["level"]) for r in rows)) == len(rows)
