"""Development menu and independent controls for causal subject histories."""

from dataclasses import dataclass, replace

import numpy as np

from .native import extension
from .subjects_history import NAMES, TEMPERATURE, VARIANTS

PRICE = (0.5, 0.75, 1.0, 1.25)
BETA = (0.25, 0.5, 1.0, 1.5, 2.0)
BASES = ("original", "retuned")
MATCH = ("cold_match", "single", "broken")
EXTRA = ("single_fit", "broken_fit")
ALL = BASES + NAMES + ("cold_match", *EXTRA)
DEPTH = (0, 24, 64)
SEEDS = (0, 9431, 9432, 9433)


@dataclass(frozen=True)
class Plan:
    method: str
    depth: int
    temperature: float
    pseudo: int
    table: str
    beta: float
    price: float

    def __post_init__(self):
        if self.method not in ALL or self.depth not in DEPTH or self.price not in PRICE:
            raise ValueError("Check operating point")
        if self.method in BASES:
            if (self.temperature, self.pseudo, self.table, self.beta) != (0.0, 0, "none", 0.0):
                raise ValueError("Base should not use history")
        elif (
            (self.variant, self.pseudo) not in VARIANTS
            or self.temperature not in TEMPERATURE
            or self.table not in ("exact", "loose")
            or self.beta not in BETA
        ):
            raise ValueError("Unknown observation model")

    @property
    def variant(self):
        return self.method.split("_")[0]

    @property
    def key(self):
        return self.method + "_" + str(self.depth)

    @property
    def signal(self):
        return self.variant, self.pseudo, self.temperature

    def priority(self, local, fee, b=None):
        if self.method in BASES:
            return local - self.price * fee
        if b is None or b.shape != local.shape:
            raise ValueError("Missing predicted correction")
        return local + self.beta * b - self.price * fee

    @classmethod
    def read(cls, r):
        return cls(
            r["method"],
            int(r["depth"]),
            float(r["temperature"]),
            int(r["pseudo"]),
            r["table"],
            float(r["beta"]),
            float(r["price"]),
        )


def order(seed, b, n):
    if seed not in SEEDS or n < 1:
        raise ValueError("Check stream")
    return np.arange(n) if seed == 0 else np.random.default_rng(seed + b).permutation(n)


def fast(priority, cost, cap=1024):
    return extension("subjects_screen").run(priority, cost, cap)[:, None, :]


def winners(panel):
    indexed = {}
    choices = {}
    for info in panel:
        cfg = Plan.read(info)
        if cfg in indexed or not np.isfinite(info["reward"]):
            raise ValueError("Duplicate or invalid choice")
        indexed[cfg] = info
        score = (-info["reward"], cfg.beta, cfg.price, cfg.temperature, cfg.pseudo, cfg.table)
        if cfg.key not in choices or score < choices[cfg.key][0]:
            choices[cfg.key] = (score, cfg)
    expected = set()
    for d in DEPTH:
        for name in BASES + NAMES:
            expected.add(name + "_" + str(d))
    if set(choices) != expected:
        raise ValueError("Missing choices")
    selected = []
    for d in DEPTH:
        anchor = choices["set_" + str(d)][1]
        for name in ALL:
            variant = name.split("_")[0]
            use = (
                replace(anchor, method=variant)
                if name in MATCH
                else choices[variant + "_" + str(d)][1]
            )
            row = indexed[use].copy()
            row.update(method=name, matched=int(name in MATCH))
            selected.append(row)
    return selected


def comparisons():
    root = "set_64"
    others = (
        "original_64",
        "retuned_64",
        "names_64",
        "shared_64",
        "cold_64",
        "mean_64",
        "posterior_64",
        "single_64",
        "broken_64",
        "fixed96",
    )
    pairs = [(root, v) for v in others] + [("cold_64", v) for v in ("original_64", "fixed96")]
    return [(a, b, m) for a, b in pairs for m in ("complete", "fraction")]
