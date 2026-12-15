"""A cheaper numerical competitor with an exact one-dimensional correction per run."""

from .native import extension
from .reveal import Schedule, _times


def corrected(session, grid):
    resolution = _times(grid, 1e-15)
    x, v, groups, start = extension("reveal_grid").refine(*session.args, resolution)
    return Schedule(x, v), groups, start
