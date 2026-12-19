from zipfile import ZipFile

import numpy as np
import pytest
from machine import profiles, writer
from machine.attributes import WIDTHS, features
from machine.inspect_input import inventory
from portable import package


@pytest.mark.parametrize("family", writer.FAMILIES)
def test_all_use_explanations_agree_with_dispatch(family):
    rng = np.random.default_rng(9529491)
    h = rng.normal(size=(125, 24))
    head = rng.normal(size=(25, sum(WIDTHS)))
    cap = 97
    x = features(h, cap, head)
    library = writer.library(family)
    loss = rng.random(size=(12, len(library), len(profiles.METRICS)))
    fitted = writer.fit(x + rng.normal(size=(12, len(x))), loss)
    view = inventory(h, cap, head, family, fitted)
    assert len(view) == 10
    for use, decision in zip(profiles.NAMES, view, strict=True):
        assert use == decision["use"]
        for rule in writer.RULES:
            c = library[writer.choose(x, fitted, use, rule)]
            assert c.key == decision[rule]
        assert decision["predicted_gain_points"] == pytest.approx(
            sum(decision["contributions_points"].values())
        )
        assert decision["predicted_gain_points"] > -1e-10
        assert decision["prefix_bytes"] < decision["full_bytes"] <= cap
    with pytest.raises(ValueError):
        inventory(h, cap, head, family, {"offsets": np.array([3])})


def test_reproducible_kit_layout(tmp_path):
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    package(a, {"z/x": b"2", "a": b"1"})
    package(b, {"a": b"1", "z/x": b"2"})
    assert a.read_bytes() == b.read_bytes()
    with ZipFile(a) as z:
        assert z.namelist() == ["Vectorai-Writer/a", "Vectorai-Writer/z/x"]
    with pytest.raises(FileExistsError):
        package(a, {})


@pytest.mark.parametrize("name", ["", ".", "..", "x/y/..", "//a", "/a", "\\a", "foo//b"])
def test_invalid_kit_names(tmp_path, name):
    with pytest.raises(ValueError):
        package(tmp_path / "a.zip", {name: b"bad"})
