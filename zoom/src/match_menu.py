"""Training-pilot method list. No method is selected on evaluation data."""

from .match_writer import Fold, Match, Repack, Route, Write
from .spine_read import Exit


def pilot(size=192):
    if size not in (32, 192):
        raise ValueError("Check pilot resolution")
    out = [
        Write("keydiff", "none", size, "keydiff"),
        Write("peak", "repeat", size),
        Write("response", "repeat", size, method="response"),
        Write("radial", "repeat", size, method="slope", radial=True),
        Write("old", "old", size, method="response"),
        Write("source", "future", size),
        Write("forecast", "future", size, method="response"),
        Write("angle", "future", size, method="slope"),
        Write("sides", "future", size, method="pair"),
        *(Fold(rule, "angle", rule) for rule in ("drop", "fold", "query", "paired")),
        Match("uniform", "repeat", size, "uniform", "reference"),
        Match("published", "repeat", size, "published", "reference"),
        Repack("no_pad", "published", 0),
        Repack("one_group", "published", 10**7),
        Match("relative", "repeat", size, "published", "relative"),
        Match("tangent", "repeat", size, "published", "slope"),
        Match("energy", "repeat", size, "energy", "relative"),
        Match("fit_energy", "repeat", size, "energy", "slope"),
        Match("turn_energy", "repeat", size, "energy", "slope", tangent=True),
        Match("once", "future", size, "energy", "relative"),
        Match("once_angle", "future", size, "energy", "slope", tangent=True),
        Route("last", "full", Exit(35, "copy", 1)),
    ]
    for rule in ("early", "two_first", "two_far", "omit", "copy", "state", "two", "slope"):
        out.append(Route(f"at24_{rule}", "angle", Exit(24, rule, 1)))
    for rule in ("copy", "slope"):
        out.append(Route(f"four_{rule}", "angle", Exit(24, rule, 4)))
        for stop in (16, 20):
            out.append(Route(f"at{stop}_{rule}", "angle", Exit(stop, rule)))
    return out


def chart(methods):
    names = ["full", "native", "blank", "int4", *(t.name for t in methods)]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate method")
    return names
