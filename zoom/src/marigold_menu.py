"""Fixed paths, controls with previously paid answers, and exact best compatible paths."""

from itertools import chain

import numpy as np

from .azalea_display import atoms
from .bind import earned
from .guten import check
from .guten_windows import QUANTUM
from .marigold import CONDITIONS
from .marigold_focus import OPTIONS
from .poppy_decision import decide
from .tulip_display import assignments

ALPHA = (0, 0.10, 0.35, 1, None)
ACCESS = (
    "poppy_field_joint",
    "poppy_field_answer",
    "poppy_field_evidence",
    "poppy_direct_joint",
    "poppy_direct_answer",
    "poppy_direct_evidence",
)
ROUTES = tuple(
    f"dynamic_{j}_{k}"
    for j in ("zero", "light", "joint", "equal", "only")
    for k in ("nested", "independent")
)
FIXED = 441
PLANS = FIXED + len(ROUTES)
FAMILIES = len(CONDITIONS) * len(OPTIONS)


def methods(regular):
    check(len(regular) == 435 and len(set(regular)) == len(regular))
    return list(regular) + list(ACCESS) + list(ROUTES)


def masks(names):
    check(len(names) == PLANS and names[-10:] == list(ROUTES))
    nested = np.array([not k.endswith("independent") for k in names])
    charged = np.array([k in ACCESS for k in names])
    check(charged.sum() == 6 and nested.sum() == 359)
    return nested, charged


def quotation(book):
    v, k = assignments(book)["raw16_100_0"]
    return [atoms(v, j, k) for j in range(30)]


def positions(g, poppy, ordered):
    check(poppy.shape == (6, 3))
    fixed = np.vstack([g.index, poppy])
    check(fixed.shape == (FIXED, 3) and np.all(fixed >= 0) and np.all(fixed < g.widths))
    for j, e in enumerate(g.edges):
        check(e[fixed[:, j], fixed[:, j + 1]][ordered[:FIXED]].all())
    return fixed


def paths(g, z, spans, mass):
    check(z.shape == (sum(g.widths), FAMILIES))
    match = (
        np.array([earned(d, spans, mass) for d in chain.from_iterable(g.levels)], "d")[:, None]
        / QUANTUM
    )
    v = np.stack(
        [z + t * match if t is not None else np.broadcast_to(match, z.shape) for t in ALPHA],
        axis=-1,
    ).reshape(len(z), -1)
    index = decide(np.split(v, np.cumsum(g.widths)[:2]), g.edges)
    return index.reshape(FAMILIES, len(ROUTES), 3)


def expand(fixed, new):
    check(fixed.shape == (FIXED, 3) and new.shape == (FAMILIES, len(ROUTES), 3))
    a = np.concatenate([np.broadcast_to(fixed, (len(new), *fixed.shape)), new], axis=1)
    return a.reshape(len(CONDITIONS), len(OPTIONS), PLANS, 3)
