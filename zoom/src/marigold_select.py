"""Paired development rule. The nine coordinate maxima can come from different policies."""

import numpy as np

from .guten import check
from .marigold import CONDITIONS
from .marigold_focus import OPTIONS
from .marigold_menu import PLANS, masks

SHAPE = (len(CONDITIONS), len(OPTIONS), PLANS)
TARGETS = ("f1", "novel", "hit")
LABELS = tuple(f"{k}_{w}" for k in TARGETS for w in (48, 112, 224))


def keys(names):
    return [
        f"{family}_{score}_{method}"
        for family in CONDITIONS
        for score in OPTIONS
        for method in names
    ]


def option_sets(names):
    nested, paid = masks(names)
    a, b, c = np.indices(SHAPE).reshape(3, -1)
    direct = a != len(CONDITIONS) - 1
    allowed = nested[c] & ~paid[c]
    approx = (b < 3) | (b == len(OPTIONS) - 1)
    return dict(
        control=direct,
        nominal=allowed & approx,
        ordered=nested[c],
        paid=paid[c],
        method=a,
        form=b,
        view=c,
    )


def pick(data, names):
    check(data.shape == (16, *SHAPE, 3, 3))
    scores = data.sum(0).reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9) * (100 / 480)
    options = keys(names)
    flags = option_sets(names)
    control = flags["control"]
    reference = scores[control].max(0)
    margin = np.round(scores - reference, 10)
    choices = []
    for i, k in enumerate((*CONDITIONS, "answer")):
        eligible = (flags["method"] == min(i, len(CONDITIONS) - 1)) & flags["nominal"]
        ids = np.flatnonzero(eligible)
        delta = margin[:, :6] if k == "answer" else margin

        def value(j, delta=delta):
            return delta[j].min(), delta[j].mean(), -j

        leader = max(ids, key=value)
        worst, mean, _ = value(leader)
        choices.append(
            dict(
                group=k,
                index=leader,
                name=options[leader],
                eligible=len(ids),
                controls=int(control.sum()),
                minimum=worst,
                mean=mean,
                **dict(zip(LABELS, scores[leader], strict=True)),
                **{"best_" + h: v for h, v in zip(LABELS, reference, strict=True)},
            )
        )
    return choices
