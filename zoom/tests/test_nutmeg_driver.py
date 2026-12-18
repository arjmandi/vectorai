"""Import the experiment entry points before restoring any private benchmark inputs."""

from importlib import import_module

import pytest

from src.moringa_grade import MEASURES


@pytest.mark.parametrize("stage", ("blocks", "grade", "views", "reference", "zoom"))
def test_nutmeg_import(stage):
    driver = import_module("experiments.nutmeg_" + stage)
    if stage in ("reference", "zoom"):
        assert driver.MEASURES == MEASURES
