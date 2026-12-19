"""A cheaper conditional evidence distribution. One visible line per article in its base law."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .two_roles import ROLES, assign
from .two_titles import PARENS
from .twowiki import HOME

CATEGORIES = [
    ["country", "location", "film_country"],
    ["born_time", "death_time", "age"],
    ["born_place", "death_place", "burial"],
    ["parent_m", "parent_f", "child", "partner", "kin", "sibling"],
    ["music", "director", "performer", "writer", "produced"],
]
GROUP = {ROLES.index(name): 32 + j for j, category in enumerate(CATEGORIES) for name in category}


def cues(question, names):
    roles = assign(question, names)
    alias = [PARENS.sub("", t) for t in names]
    return [
        (r, GROUP.get(r, r), [s for j, s in enumerate(alias) if i != j])
        for i, r in enumerate(roles)
    ]


@dataclass
class Linear:
    weights: np.ndarray

    @staticmethod
    def load(release):
        with np.load(HOME / f"linear-{release}.npz") as f:
            return Linear(f["weights"])

    def values(self, lines, cue):
        return extension("two_linear").read(self.weights, lines, *cue)

    def coordinates(self, question, names, texts):
        return np.vstack(
            [
                design(self.values(lines, cue))
                for lines, cue in zip(texts, cues(question, names), strict=True)
            ]
        )


def design(logits):
    z = np.asarray(logits, "f")
    start = z.max()
    t = np.exp(z - start)
    prob = t / t.sum()
    gap = start - np.partition(z, -2)[-2] if len(z) > 1 else 30.0
    return np.column_stack(
        (
            prob,
            z,
            z - start,
            np.full_like(z, prob.max()),
            np.full_like(z, gap),
            np.full_like(z, (prob**2).sum()),
        )
    )
