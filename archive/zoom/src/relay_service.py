"""Two exact decision paths, sharing the published reader's tokenization and neural work."""

from contextlib import contextmanager
from dataclasses import dataclass

from . import clerk
from .enumeration import DIR
from .enumeration_addresses import Surface
from .membership import endpoints, vocabulary
from .relay import Forecast, solve
from .tally_choice import LEVELS, MINIMUM, STAGES, Decision

HOME = DIR / "relay-live"


def path(rep, mode, pilot=False):
    if mode not in clerk.methods() or (rep not in clerk.PASSES if not pilot else rep != 0):
        raise ValueError("Check assignment")
    return HOME / ("pilot" if pilot else "test") / f"{rep}-{mode}"


def single(x, observation, d):
    scores, h = observation
    if d.path:
        raise ValueError("Expected count reader")
    table = solve(
        endpoints(scores, d.temperature, d.fee),
        vocabulary(x.words),
        round(d.price - 0.125, 3),
        "hybrid",
        Forecast(h, d.trust, d.head, d.null),
    )
    shown = d.read(x, table, table.prior)
    surface = Surface.from_request(x)
    return tuple(surface.convert(shown[k]) for k in LEVELS)


@dataclass(frozen=True)
class FullTable:
    """The purchase model can inspect every column of the earlier screened table."""

    decision: Decision

    @property
    def depth(self):
        return self.decision.depth

    def menu(self, request, raw):
        fields, heads = raw
        ix = STAGES.index(self.depth)
        d = self.decision
        if d.path:
            raise ValueError("Expected count reader")
        table = solve(
            endpoints(fields[ix], d.temperature, d.fee),
            vocabulary(request.words),
            MINIMUM,
            "hybrid",
        )
        return table, table.mixture(heads[ix], d.trust, d.head, d.null)


@contextmanager
def dispatch():
    """Limit the two substitutions to a fresh, single-policy worker. Keep the pilot oracle intact."""
    if clerk.refined is single:
        raise RuntimeError("Nested worker")
    original, combine = clerk.refined, clerk.combine

    def both(xs, rows, selected, observations, d, classes):
        return combine(xs, rows, selected, observations, FullTable(d), classes)

    try:
        clerk.refined = single
        clerk.combine = both
        yield
    finally:
        clerk.refined, clerk.combine = original, combine


@contextmanager
def storage(reader):
    """Use a separate output directory while preserving the original receipt format."""
    if reader.HOME != clerk.HOME or reader.HOME == HOME:
        raise ValueError("Wrong service path")
    try:
        reader.HOME = HOME
        yield
    finally:
        reader.HOME = clerk.HOME
