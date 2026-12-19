"""Validated, user-selectable purposes. These are adjustable research preferences."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

FILE = Path(__file__).with_name("profiles.json")
METRICS = (
    "state",
    "facts",
    "polarity",
    "wording",
    "scales",
    "links",
    "changes",
    "recent",
    "aggregate",
    "early",
    "unsafe",
    "prefix",
    "revision",
    "work",
    "rate",
)


@dataclass(frozen=True)
class Profile:
    index: int
    key: str
    name: str
    purpose: str
    protect: tuple
    weights: object
    evaluation: str
    failure: str
    extra_input: str

    def vector(self):
        return np.array([self.weights.get(k, 0) for k in METRICS], dtype=float) / 100.0

    def loss(self, values):
        # Zero-weight outcomes need not be evaluated in single-profile dispatch.
        missing = set(self.weights) - set(values)
        if missing:
            raise ValueError(f"No measurement for {sorted(missing)}")
        terms = {k: np.asarray(values[k], dtype=float) for k in self.weights}
        if any(not np.all(np.isfinite(v) & (v >= 0) & (v <= 1)) for v in terms.values()):
            raise ValueError("Expected a finite unit loss per criterion")
        return sum(self.weights[k] * v for k, v in terms.items()) / 100.0


def load(path=FILE):
    table = {}
    data = json.loads(path.read_text())
    for i, raw in enumerate(data):
        w = raw.pop("weights")
        if (
            not w
            or not set(w).issubset(METRICS)
            or any(type(v) is not int or v <= 0 for v in w.values())
            or sum(w.values()) != 100
        ):
            raise ValueError(
                "Use known nonnegative metrics with positive integer weights totaling 100"
            )
        p = Profile(i, protect=tuple(raw.pop("protect")), weights=MappingProxyType(w), **raw)
        if p.key in table or not p.name or not p.protect:
            raise ValueError("Duplicate or incomplete application profile")
        table[p.key] = p
    if not table or len(table) > 255:
        raise ValueError("Expected 1 to 255 application profiles")
    return MappingProxyType(table)


PROFILES = load()
NAMES = tuple(PROFILES)
WEIGHTS = np.stack([p.vector() for p in PROFILES.values()])


def profile(key):
    try:
        return PROFILES[key]
    except KeyError:
        raise ValueError(f"Unknown purpose {key!r}. Expected one of {NAMES}") from None
