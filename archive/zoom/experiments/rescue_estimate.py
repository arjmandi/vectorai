"""Verify the initial and reduced views before mixing them."""

from src.beacon import require
from src.nearby import design
from src.rescue import Mixed
from src.rescue_model import HOME, Models

from .gather_grade import access
from .nearby_data import file_digest
from .reader_replay import records


def initial(y, words, matches, view="field"):
    require(
        {r["inventory"] for r in records("rescue_fit")} == {file_digest(HOME / "models.json")},
        "Wrong estimates",
    )
    bag = words.features(y, "bag")
    rich = access(view).observe(y, words, matches, design(y, bag))
    reduced = Models(view).observe(y, bag, matches)
    return rich, reduced


def prepare(inputs, before, after):
    a = Mixed(*inputs, before, after)
    a.before_time = before
    return a
