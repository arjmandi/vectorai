import csv
from pathlib import Path

import pytest

from src.triangle import explicit_loop, exposed, tally, trace


@pytest.mark.parametrize("d", [64, 128])
def test_closed_form(d):
    for n in list(range(65)) + [129, 512, 6157, 8193]:
        for t in list(range(1, 145)) + [510, 511, 512, 514]:
            result = explicit_loop(n, t, d)
            assert exposed(n, t, d) == len(result)
            if result:
                assert result[0][0] == 0


def test_equal_remainder_does_not_imply_error():
    assert exposed(97, 63, 128) == 14
    assert exposed(97, 63, 64) == 30
    assert exposed(112, 48) == 0
    assert exposed(111, 49) == 0
    assert exposed(97, 64) == 0
    assert exposed(97, 15) == 0
    assert explicit_loop(97, 63)[0] == (0, 14)


def test_mask_records():
    f = Path(__file__).resolve().parents[1] / "results/folio_triangle.csv"
    with f.open() as src:
        items = list(csv.DictReader(src))
    assert len(items) == 116
    for entry in items:
        n, t, d = [int(entry[h]) for h in ("prior", "active", "width")]
        possible = exposed(n, t, d) if entry["device"] == "gpu" else 0
        assert possible == int(entry["shortcut_wrong_rows"])
        assert int(entry["fixed_wrong_rows"]) == 0


def test_inherited_and_trim():
    path = list(trace([(160, 0), (672, 97), (733, 615), (832, 615), (721, 609)]))
    assert [x.first for x in path] == [None, 609, 609, 609, None]
    assert [x.inherited for x in path] == [False, False, True, True, False]
    assert [x.last for x in path][:2] == [160, 63]
    s = tally(path)
    assert (s["affected"], s["both"], s["warm"]) == (3, 1, 4)


def test_invalid():
    for a in [[(3, 1)], [(2, 0), (8, 3)], [(7, 0), (4, 4)], [(3, -2)], [(1.0, 0)]]:
        with pytest.raises(ValueError):
            list(trace(a))
    for fn in (exposed, explicit_loop):
        for args in ((1, 0, 64), (1, 3, 111), (-7, 1, 128)):
            with pytest.raises(ValueError):
                fn(*args)
