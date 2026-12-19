"""Finite action upper bounds for routing among saved predictions, with no recombination."""

import numpy as np

from .response_audit import check


def attainable(credit, comparison):
    check(
        credit.ndim == 2
        and len(credit) > 0
        and credit.shape[1] > 0
        and comparison.shape == (len(credit),)
        and np.isin(credit, (0, 1)).all()
        and np.isin(comparison, (0, 1)).all()
    )
    possible = np.any(credit, axis=1)
    reference = comparison.astype(bool)
    best = int(np.max(np.sum(credit, axis=0)))
    correct = int(possible.sum())
    check(best <= correct <= len(possible))
    return dict(
        cases=len(credit),
        choices=credit.shape[1],
        best=best,
        possible=correct,
        reference=int(reference.sum()),
        both=int(np.sum(reference & possible)),
        only_reference=int(np.sum(reference & ~possible)),
        only_menu=int(np.sum(~reference & possible)),
        neither=int(np.sum(~reference & ~possible)),
        extra=correct - best,
    )


def route_panel(outcomes, groups, control, subsets, stage, names):
    check(outcomes.ndim == 3 and outcomes.shape[2] == len(names))
    for k, index in groups.items():
        check(min(index) >= 0 and max(index) < outcomes.shape[1] and len(set(index)) == len(index))
        for part, mask in subsets:
            for j, name in enumerate(names):
                a = outcomes[mask, :, j]
                yield dict(
                    menu=k,
                    part=part,
                    stage=stage,
                    outcome=name,
                    **attainable(a[:, index], a[:, control]),
                )
