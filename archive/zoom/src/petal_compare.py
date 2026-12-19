"""Measure only numerical equivalence, with no reference labels."""

import numpy as np

from .petal import check


def deviations(expected, observed):
    check(expected.ndim == 3 and expected.shape == observed.shape and len(expected))
    check(np.isfinite(expected).all() and np.isfinite(observed).all())
    old = expected[:, -1].astype("d")
    new = observed[:, -1].astype("d")
    gap = old - new
    errors = np.ptp(gap, axis=1)
    sorted_scores = np.sort(old, axis=1)
    lead = sorted_scores[:, -1] - sorted_scores[:, -2]
    flip = old.argmax(1) != new.argmax(1)
    check(np.all((lead <= errors + 1e-10) | ~flip))
    return dict(
        max_all=float(np.max(abs(expected - observed))),
        max_last=float(np.max(abs(gap))),
        max_margin=float(errors.max()),
        mean_margin=float(errors.mean()),
        changed=int(flip.sum()),
        uncertain=int((lead <= errors + 1e-10).sum()),
        max_tie=float(lead[flip].max(initial=0)),
    )


def scan(data, scores, level):
    """Compare exact word boundary scores with interpolation on the proposed coarsenings."""
    edges = data["edges"]
    q = data["items"]
    y = scores[:, -1, 0].astype("d") - scores[:, -1, 1]
    check(len(y) == len(q) == edges[-1])
    out = []
    for i, (a, b) in enumerate(zip(edges, edges[1:], strict=False)):
        cols = q[a:b, 5] - q[a, 3]
        check(np.array_equal(cols, np.arange(b - a)))
        v = y[a:b]
        mask = q[a:b, 6] <= level
        estimate = np.interp(cols, cols[mask], v[mask])
        grad = np.diff(v)
        pred = np.diff(estimate)
        true = int(grad.argmax())
        best = int(pred.argmax())
        hits = np.flatnonzero(pred >= pred.max() - 1e-10)
        right = np.flatnonzero(mask)[1:]
        width = np.diff(np.flatnonzero(mask))
        changes = np.diff(v[mask])
        height = changes / width
        check(np.allclose(np.repeat(height, width), pred))
        check(abs(np.dot(height, width) - (v[-1] - v[0])) < 1e-10)
        k = int(np.searchsorted(right, true + 1))
        cells = np.flatnonzero(height >= height.max() - 1e-10)
        out.append(
            dict(
                core=i,
                level=level,
                words=len(grad),
                probes=int(mask.sum()),
                extent=float(v[-1] - v[0]),
                absolute=float(abs(grad).sum()),
                retained=float(abs(changes).sum()),
                error=float(abs(v - estimate).sum()),
                maximum=float(np.max(abs(v - estimate))),
                marginal=float(abs(pred - grad).sum()),
                hidden=int((~mask).sum()),
                changed=int(((v > 0) != (estimate > 0)).sum()),
                opposite=int((grad * pred < 0).sum()),
                flat=int((pred == 0).sum()),
                peak=int(best == true),
                tied=int(true in hits),
                cover=int(k in cells),
                multiplicity=int(len(hits)),
                width=int(width[cells].sum()),
            )
        )
    return out
