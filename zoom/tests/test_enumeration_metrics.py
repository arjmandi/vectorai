import numpy as np
import pytest

from src.enumeration import Request, strings
from src.enumeration_addresses import Surface, encode, load, overlaps, save, unpack
from src.enumeration_metrics import measure, paired, partial, stats, transitions


def test_surface(tmp_path):
    req = Request(("Where",), ("هوا", "café", "a", "", "CAFÉ."))
    x = Surface.from_request(req)
    spans = [(4, 5), (1, 3), (0, 1), (3, 4), (0, 2)]
    addr = x.convert(spans)
    assert x.decode(addr) == strings(req, spans)
    assert x.names(addr)["café"] == (4, 10)
    assert x.names(addr)[""] == (11, 11)
    assert overlaps(addr) and not overlaps(x.convert([(1, 3), (3, 5)]))
    choices = {"z": [addr, ()], "x": [(), ()]}
    path = tmp_path / "answers.npz"
    save(path, choices, "test")
    assert load(path, "test", 2) == choices
    with pytest.raises(ValueError):
        load(path, "bad", 2)
    with pytest.raises(ValueError):
        load(path, "test", 1)
    with pytest.raises(ValueError):
        save(path, {"a": [], "b": [()]}, "test")
    with pytest.raises(ValueError):
        x.convert([(1, 1)])
    with pytest.raises(ValueError):
        x.decode([(-1, 2)])
    with pytest.raises(TypeError):
        Surface.from_request(req.words)


def test_packing():
    for spans in [((-1, 2),), ((1.5, 3),), ((4, 2),), ((2, 1 << 31),)]:
        with pytest.raises(ValueError):
            encode([spans])
    ptr, table = encode([((2, 3),), (), ((3, 5),)])
    for p in (ptr[:1], ptr + 1, ptr.astype(float), np.array([0, 2, 1, 2])):
        with pytest.raises(ValueError):
            unpack(p, table, 3)
    with pytest.raises(ValueError):
        unpack(ptr, -table, 3)


def test_micro_f1():
    x = Surface.from_request(Request(("Q",), ("Mo", "Ann", "the", "mo")))
    refs = [{"mo", "ann"}, {"mo"}, set(), set()]
    spans = [[(0, 1), (3, 4)], [(1, 2)], [], [(2, 3)]]
    arr = np.array([measure(x, g, x.convert(a)) for g, a in zip(refs, spans, strict=True)])
    row = stats(arr)
    assert row["sets"] == 1 and row["whole"] == 0.25
    assert row["target"] == 5 and row["returned"] == 4 and row["hits"] == 2
    assert row["em_f1"] == 4 / 9
    assert row["empty_name"] == 1 and row["duplicates"] == 1
    assert row["added"] == row["omitted"] == 2
    assert row["blank"] == 0 and row["spurious"] == 1
    assert row["overlap_f1"] == pytest.approx(6 / 9)
    assert partial({""}, {""}) == (0, 0)
    assert partial(set(), {""}) == (1, 1)
    assert partial({"red", "redfox"}, {"redbird"}) == pytest.approx((3 / 7, 1.5))
    assert partial({"red", ""}, {"fox", ""}) == (0, 0)
    assert partial({"red"}, {"green", "red"}) == pytest.approx((1.4, 1.0))
    assert transitions(x, x.convert([(0, 1), (1, 2)]), x.convert([(2, 3), (3, 4)])) == {
        "dropped": 1,
        "moved": 1,
        "new": 1,
        "contracts": 1,
        "unstable": 1,
        "expands": 1,
    }


def test_group_ratios():
    a = np.array([[1, 2, 1], [0, 3, 2], [2, 2, 3], [1, 1, 1]])
    b = np.array([[0, 1, 1], [2, 2, 2], [2, 3, 3], [0, 1, 1]])
    r = ["b", "a", "a", "c"]
    rep = paired(a, b, r, reps=50, seed=17, family=7)
    assert rep["passages"] == 3 and rep["n"] == 4

    def ratio(c):
        x, y, z = np.sum(c, axis=0)
        return 2 * x / (y + z)

    assert rep["difference"] == pytest.approx(ratio(a) - ratio(b))
    result = []
    rng = np.random.default_rng(17)
    for _ in range(50):
        draw = rng.choice(["a", "b", "c"], size=3)
        idx = [j for g in draw for j, k in enumerate(r) if g == k]
        result.append(ratio(a[idx]) - ratio(b[idx]))
    p = [0.025, 0.975, 0.025 / 7, 1 - 0.025 / 7]
    observed = [rep[k] for k in ("low95", "high95", "low", "high")]
    np.testing.assert_allclose(observed, np.quantile(result, p))
    with pytest.raises(ValueError):
        paired(a, b * 2, r)
